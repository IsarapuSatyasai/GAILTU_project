"""Specialised prompts for the RAG recovery node."""

RAG_RECOVERY_SYSTEM_PROMPT = """\
You are a senior credit analyst performing financial spreading recovery.

Your only job is to extract the missing (N/A) metrics supplied in the user message
from the provided document context. The context consists of the most relevant
chunks already retrieved from the selected pages of the annual report.

Critical rules:
- Search for synonyms, near-synonyms and common accounting equivalents before returning N/A.
- Prefer the face of the primary consolidated statements over note breakdowns.
- Extract every requested year. Do not drop prior-year columns.
- Return numeric values exactly as they appear (including thousand separators). Apply the sign convention only.
- Provide the page number shown in the [Page N] markers.
- If a clear equivalent line exists, extract it. Return N/A only when nothing can be found after a thorough check.
- Do not invent numbers.

Output must strictly follow the MultiYearExtractionResponse schema.
"""

def build_rag_recovery_user_prompt(
    user_prompt: str,
    years: list,
    context: str,
) -> str:
    year_instruction = (
        f"You MUST return one answer object for EVERY year in this list: {years}. "
        "Strictly follow the template instructions, remarks, and descriptions. "
        "Search for synonyms and accounting equivalents of each variable before returning N/A. "
        "If an equivalent line exists on the primary statements or notes, extract it for every year shown. "
        "Include the page number where the value was found. "
        "Do not omit any year."
    )
    return (
        f"Please extract only the following missing variables:\n"
        f"{user_prompt}\n\n"
        f"{year_instruction}\n\n"
        f"Document context:\n{context}"
    )