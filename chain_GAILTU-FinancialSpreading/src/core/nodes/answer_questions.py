from typing import List, Dict, Any, Optional
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import re

from langchain_core.messages import HumanMessage, SystemMessage

from graph.graph_state import FinancialGraphState
from prompts.system_prompt import SYSTEM_PROMPT
from prompts.user_prompt import get_user_prompt
# from prompts.worksheet_rules import get_worksheet_rules
from models import MultiYearExtractionResponse
from config import get_settings

# TEST_WORKSHEET = "Income_Statement"  # set to "Income_Statement" only for testing
TEST_WORKSHEET = None

# --- Batched extraction settings ---
BATCH_SIZE = 20      # metrics per LLM call (per worksheet chunk)
MAX_WORKERS = 4      # parallel LLM calls
RETRY_PASSES = 1     # extra passes for variables the LLM did not return

def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().lower()

def _make_batches(metrics: List[Dict[str, Any]], size: int) -> List[List[Dict[str, Any]]]:
    """Split metrics into chunks of `size`, never mixing worksheets in one chunk."""
    by_worksheet: Dict[str, List[Dict[str, Any]]] = {}
    for metric in metrics:
        by_worksheet.setdefault(metric.get("worksheet"), []).append(metric)
    batches = []
    for items in by_worksheet.values():
        for i in range(0, len(items), size):
            batches.append(items[i:i + size])
    return batches

def _answer_rank(answer: Any) -> tuple:
    """Prefer found values over N/A, then higher confidence."""
    found = str(answer.answer).strip().upper() not in ("N/A", "NA", "", "NONE")
    try:
        confidence = float(answer.confidence or 0)
    except (TypeError, ValueError):
        confidence = 0.0
    return (found, confidence)

def extract_in_batches(
    structured_llm,
    shared_prefix: str,
    metrics: List[Dict[str, Any]],
    years: List[Optional[int]],
    errors: List[str],
) -> List[Any]:
    """Extract metrics with parallel per-worksheet batches plus a retry pass for unreturned variables.

    `shared_prefix` (document context + instructions) is identical for every call and placed
    before the variable list so the provider's prompt cache can be reused across batches.
    """
    by_key = {(_norm(m.get("worksheet")), _norm(m.get("variable"))): m for m in metrics}
    var_counts = Counter(_norm(m.get("variable")) for m in metrics)
    by_var = {_norm(m.get("variable")): m for m in metrics if var_counts[_norm(m.get("variable"))] == 1}
    year_filter = years != [None]
    expected_years = years if year_filter else [None]

    best: Dict[tuple, Any] = {}
    dropped = 0

    def run_batch(batch):
        content = (
            shared_prefix
            + get_worksheet_rules(batch[0].get("worksheet", "")) + "\n"
            + "Please extract the following variables:\n" + get_user_prompt(batch)
        )
        return structured_llm.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=content)])

    def collect(batch, future):
        nonlocal dropped
        try:
            response: MultiYearExtractionResponse = future.result()
        except Exception as exc:
            errors.append(
                f"Batch extraction error ({batch[0].get('worksheet')}, {len(batch)} metrics): {exc}"
            )
            return
        errors.extend(response.errors or [])
        for answer in response.answers:
            metric = by_key.get((_norm(answer.worksheet), _norm(answer.variable))) \
                or by_var.get(_norm(answer.variable))
            if metric is None:
                dropped += 1
                continue
            if year_filter and answer.year not in years:
                continue
            # use canonical template names so alignment matches exactly
            answer.worksheet = metric["worksheet"]
            answer.variable = metric["variable"]
            key = (_norm(answer.worksheet), _norm(answer.variable), answer.year if year_filter else None)
            if key not in best or _answer_rank(answer) > _answer_rank(best[key]):
                best[key] = answer

    pending = _make_batches(metrics, BATCH_SIZE)
    cache_warm = False
    for attempt in range(RETRY_PASSES + 1):
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            if not cache_warm and len(pending) > 1:
                # Run one batch alone first so the shared document prefix is cached;
                # parallel cold calls would each re-process the full context.
                first = pending[0]
                collect(first, pool.submit(run_batch, first))
                pending = pending[1:]
            cache_warm = True
            futures = {pool.submit(run_batch, batch): batch for batch in pending}
            for future in as_completed(futures):
                collect(futures[future], future)

        missing = [
            m for m in metrics
            if any((_norm(m.get("worksheet")), _norm(m.get("variable")), y) not in best for y in expected_years)
        ]
        if not missing or attempt == RETRY_PASSES:
            if missing:
                errors.append(f"{len(missing)} variables still not returned after {RETRY_PASSES} retry pass(es)")
            break
        errors.append(f"Retry pass {attempt + 1}: re-requesting {len(missing)} unreturned variables")
        pending = _make_batches(missing, BATCH_SIZE)

    if dropped:
        errors.append(f"Dropped {dropped} answers for variables not in the template")
    return list(best.values())

def build_hyperlink(page_number: Optional[int], source_link: str) -> str:
    if page_number is not None and page_number != -1 and source_link:
        return f'=HYPERLINK("{source_link}#page={page_number}", "Page {page_number}")'
    return "N/A"

_FORMULA_ALLOWED = re.compile(r"^[\d\s,.+\-*/()]+$")

def evaluate_numeric_formula(formula: Optional[str]) -> Optional[float]:
    """Safely evaluate a formula made only of numbers and + - * / ( ). Returns None if not purely numeric."""
    import ast
    import operator

    if not formula or not isinstance(formula, str):
        return None
    expr = formula.strip()
    if not _FORMULA_ALLOWED.match(expr) or not re.search(r"[+\-*/]", expr.lstrip("-")):
        return None
    # drop thousand separators: digits,3-digits groups (e.g. 309,631 -> 309631)
    expr = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", expr)
    if "," in expr:
        return None

    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = _eval(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        raise ValueError("unsupported expression")

    try:
        return _eval(ast.parse(expr, mode="eval"))
    except (ValueError, SyntaxError, ZeroDivisionError):
        return None

def format_like_source(value: float, formula: str) -> str:
    """Format with thousand separators and the max number of decimals used in the formula operands."""
    decimals = max((len(d) for d in re.findall(r"\.(\d+)", formula)), default=0)
    return f"{value:,.{decimals}f}"

def recompute_formula_answers(answers: List[Any], errors: List[str]) -> None:
    """Replace LLM arithmetic with a code-computed value whenever the formula is purely numeric."""
    for answer in answers:
        value = evaluate_numeric_formula(getattr(answer, "formula", None))
        if value is None:
            continue
        # keep the bracket presentation of the LLM answer (costs shown as "(x)")
        bracketed = str(answer.answer).strip().startswith("(") or value < 0
        computed = format_like_source(abs(value), answer.formula)
        if bracketed:
            computed = f"({computed})"
        if computed != str(answer.answer).strip():
            errors.append(
                f"Formula recomputed for '{answer.variable.strip()}' ({answer.year}): "
                f"LLM answer {answer.answer} -> {computed} from '{answer.formula}'"
            )
            answer.answer = computed

_DASH_ONLY = re.compile(r"^[\-\u2010-\u2015\u2212]+$")
_MINUS_NUMBER = re.compile(r"^[\-\u2010-\u2015\u2212]\s*(\d[\d,.]*)$")

def normalize_answer_sign(value: Any) -> Any:
    """Apply the sign convention deterministically.

    - '-1,234' / '−1,234' -> '(1,234)' (negatives are written in parentheses)
    - dash-only values ('-', '–', '—') -> '0'
    """
    if not isinstance(value, str):
        return value
    text = value.strip()
    if _DASH_ONLY.match(text):
        return "0"
    match = _MINUS_NUMBER.match(text)
    if match:
        return f"({match.group(1)})"
    return text

def normalize_answer_signs(answers: List[Any], errors: List[str]) -> None:
    changed = 0
    for answer in answers:
        new_value = normalize_answer_sign(answer.answer)
        if new_value != answer.answer:
            answer.answer = new_value
            changed += 1
    if changed:
        errors.append(f"Sign normalisation applied to {changed} answers")

def _signed_number(value: Any) -> Optional[float]:
    text = str(value).strip().replace(",", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number

def compute_income_statement_subtotals(answers: List[Any], excel_data: List[Dict[str, Any]], errors: List[str]) -> None:
    """Calculate Income_Statement subtotal rows in template row order.

    Subtotal rows = rows with a template formula marker, plus NET INCOME BEFORE EXTRAORDINARIES.
    Up to and including NET INCOME each subtotal = previous subtotal + signed sum of the rows in between
    (GROSS INCOME -> Sustainable EBITDA -> EBITDA -> EBIT -> EBT -> NIBE -> NET INCOME).
    After NET INCOME a subtotal (e.g. DIVIDENDS AND ADJUSTMENTS) is the sum of its own rows only,
    and stays N/A when none of them has a value.
    """
    rows = sorted(
        (m for m in excel_data if m.get("worksheet") == "Income_Statement"),
        key=lambda m: m.get("row_id") or 0,
    )
    nibe = _norm("NET INCOME BEFORE EXTRAORDINARIES")
    is_subtotal = lambda m: bool(str(m.get("formula") or "").strip()) or _norm(m["variable"]) == nibe
    by_key = {(_norm(a.variable), a.year): a for a in answers if a.worksheet == "Income_Statement"}
    years = {a.year for a in answers if a.worksheet == "Income_Statement"}

    for year in years:
        running, section, section_count, cumulative = 0.0, 0.0, 0, True
        for m in rows:
            answer = by_key.get((_norm(m["variable"]), year))
            if not is_subtotal(m):
                number = _signed_number(answer.answer) if answer is not None else None
                if number is not None:
                    section += number
                    section_count += 1
                continue
            value = (running if cumulative else 0.0) + section
            if answer is not None and (cumulative or section_count):
                answer.answer = f"({abs(value):,.0f})" if value < 0 else f"{value:,.0f}"
                answer.formula = "calculated subtotal"
                errors.append(f"{m['variable'].strip()} ({year}) calculated: {answer.answer}")
            if cumulative:
                running = value
            section, section_count = 0.0, 0
            if _norm(m["variable"]) == "net income":
                cumulative = False

def align_answers_to_template(excel_data, extracted_answers):
    answer_map = {
        (a["worksheet"], a["variable"]): a
        for a in extracted_answers
        if (a["worksheet"], a["variable"]) in {
            (m["worksheet"], m["variable"]) for m in excel_data
        }
    }
    final = []
    for metric in excel_data:
        key = (metric["worksheet"], metric["variable"])
        answer = answer_map.get(key)
        if answer is None:
            answer = {
                "worksheet": metric["worksheet"],
                "variable": metric["variable"],
                "answer": "N/A",
                "confidence": 0.0,
                "page_number": -1,
                "source_fields": [],
                "formula": None,
                "source_link": "N/A",
                "source_heading": None,
                "source_text": None,
            }
        final.append(answer)
    return final

def detect_years(selected_pages: List[Dict[str, Any]]) -> List[int]:
    candidates = Counter()
    year_patterns = [
        r"(?:december|jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?)\s+\d{1,2},?\s*(20[1-3]\d)",
        r"(?:^|\s)(?:\d{1,2}[/-]\d{1,2}[/-]|20[1-3]\d[/-]\d{1,2}[/-])(20[1-3]\d)",
        r"(?:years?|period)\s+ended\s+(20[1-3]\d)",
        r"(?:as\s+(?:at|of))\s+(20[1-3]\d)",
        r"\b(20[1-3]\d)\b",
    ]
    financial_context = [
        "balance sheet", "income statement", "cash flow", "statement of",
        "financial", "assets", "liabilities", "revenue", "net income",
        "total assets", "summary", "creditlens", "rabodet", "statement date",
    ]
    ignore_context = [
        "prepared:", "prepared ", "printed:", "print date",
        "generated:", "generated ", "exported:", "exported ",
    ]
    for page in selected_pages:
        text = page.get("text", "") or ""
        lower = text.lower()
        if not any(ctx in lower for ctx in financial_context):
            continue
        for pattern in year_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                year = int(match.group(1))
                if not (2010 <= year <= 2035):
                    continue
                start = max(0, match.start() - 40)
                end = min(len(lower), match.end() + 10)
                nearby = lower[start:end]
                if any(ctx in nearby for ctx in ignore_context):
                    continue
                candidates[year] += 1
    if not candidates:
        return []
    top = [y for y, _ in candidates.most_common(2)]
    return sorted(top, reverse=True)

def answer_questions(state: FinancialGraphState) -> dict:
    excel_data = state.get("excel_data", [])
    errors = list(state.get("errors", []))
    selected_pages = state.get("selected_pages", [])

    selected_pages = sorted(
    selected_pages,
    key=lambda p: p.get("page_number", 0),
    reverse=True
    )

    metrics = excel_data
    if TEST_WORKSHEET:
        metrics = [m for m in excel_data if m.get("worksheet") == TEST_WORKSHEET]

    if not selected_pages or not metrics:
        empty = align_answers_to_template(excel_data, [])
        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": {},
            "years": [],
            "errors": errors + ["No metrics or pages selected."],
        }

    years = detect_years(selected_pages)
    if not years:
        years = [None]

    llm = state.get("llm")
    structured_llm = llm.with_structured_output(MultiYearExtractionResponse).with_retry(
        wait_exponential_jitter=True, stop_after_attempt=3
    )

    pdf_file_name = state.get("pdf_file_name", "")
    settings = get_settings()
    source_link = settings.sharepoint_link + pdf_file_name.replace(" ", "%20")

    full_context = "\n\n".join(
        f"--- PDF Page {page.get('page_number', i + 1)} ---\n{page.get('text', '')}"
        for i, page in enumerate(selected_pages)
    )

    year_instruction = (
        f"Extract every variable only for these years: {years}. "
        "Do not include any other years. "
        "Return one answer object per variable per year. "
        "Include the year field on every answer. "
        "Return numeric answers with the thousand separators as printed and apply the sign convention of the system prompt."
        if years != [None]
        else "Extract the most recent period available."
    )

    # Identical for every batch -> kept first so the prompt cache is reused.
    shared_prefix = (
        f"Document context:\n{full_context}\n\n"
        f"{year_instruction}\n\n"
        "Use only the supplied document context. "
        "For page_number, return the physical PDF page number shown in the context header.\n\n"
    )

    try:
        extracted = extract_in_batches(structured_llm, shared_prefix, metrics, years, errors)
        recompute_formula_answers(extracted, errors)
        normalize_answer_signs(extracted, errors)
        compute_income_statement_subtotals(extracted, excel_data, errors)

        answers_by_year = defaultdict(list)
        for answer in extracted:
            if years != [None] and answer.year not in years:
                continue
            answer.source_link = build_hyperlink(answer.page_number, source_link)
            year_key = answer.year if answer.year is not None else years[0]
            answers_by_year[year_key].append(answer.model_dump())

        aligned_by_year = {}
        for year, year_answers in answers_by_year.items():
            aligned_by_year[year] = align_answers_to_template(excel_data, year_answers)

        latest = years[0] if years and years[0] is not None else next(iter(aligned_by_year), None)
        latest_answers = aligned_by_year.get(latest, align_answers_to_template(excel_data, []))

        return {
            "years": [y for y in years if y is not None],
            "answers_by_year": aligned_by_year,
            "original_answers": latest_answers,
            "answers": latest_answers,
            "errors": errors,
        }

    except Exception as exc:
        errors.append(f"Bulk LLM extraction error: {exc}")
        empty = align_answers_to_template(excel_data, [])
        return {
            "original_answers": empty,
            "answers": empty,
            "answers_by_year": {},
            "years": [],
            "errors": errors,
        }