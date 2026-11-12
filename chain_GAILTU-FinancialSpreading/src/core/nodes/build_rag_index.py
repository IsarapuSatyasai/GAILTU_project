"""nodes/rag_recovery.py
RAG recovery inspired by the Credit chain LCEL pattern.
"""

from typing import List, Dict, Any
from collections import defaultdict
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda,
    RunnablePassthrough,
)

from graph.graph_state import FinancialGraphState
from prompts.system_prompt import SYSTEM_PROMPT
from prompts.user_prompt import get_user_prompt
from models import MultiYearExtractionResponse
from config import get_settings
from nodes.answer_questions import build_hyperlink

# Reuse the same style of config + chain builder if available
try:
    from custom_lcel_components.chains import get_sentence_window_rag_chain_from_config
    HAS_CUSTOM_LCEL = True
except ImportError:
    HAS_CUSTOM_LCEL = False

def _norm(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", str(text).strip().lower())

def merge_answers(primary: List[Dict[str, Any]], recovered: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    recovered_map = {
        (_norm(a["worksheet"]), _norm(a["variable"])): a
        for a in recovered
    }
    merged = []
    for ans in primary:
        key = (_norm(ans["worksheet"]), _norm(ans["variable"]))
        if ans.get("answer") in (None, "", "N/A") and key in recovered_map:
            merged.append(recovered_map[key])
        else:
            merged.append(ans)
    return merged

def format_docs(docs):
    return "\n\n".join(
        f"--- PDF Page {d.metadata.get('page_number', '?')} ---\n{d.page_content}"
        for d in docs
    )

def build_rag_index(state: FinancialGraphState) -> dict:
    answers = state.get("answers", [])
    years = state.get("years", [])
    errors = list(state.get("errors", []))
    vectorstore = state.get("vectorstore")
    selected_pages = state.get("selected_pages", [])

    na_metrics = [a for a in answers if a.get("answer") in (None, "", "N/A")]
    if not na_metrics:
        return {
            "answers": answers,
            "answers_by_year": state.get("answers_by_year", {}),
        }

    settings = get_settings()
    llm = state.get("llm")
    structured_llm = llm.with_structured_output(MultiYearExtractionResponse)
    source_link = settings.sharepoint_link + state.get("pdf_file_name", "").replace(" ", "%20")

    # Config in the same style as the Credit chain
    config = {
        "llm_model": settings.azure_openai_deployment,
        "temperature": settings.llm_temperature,
        "top_p": settings.llm_top_p,
        "embedding_model_name": settings.rag_embedding_model,
        "similarity_top_k": getattr(settings, "rag_similarity_top_k", 20),
        "sentence_chunker_window_size": getattr(settings, "rag_sentence_window_size", 5),
        "rerank_args": {
            "top_n": getattr(settings, "rag_rerank_top_n", 10),
            "model": getattr(settings, "rag_rerank_model", "cross-encoder/ms-marco-MiniLM-L-2-v2"),
        },
        "source_key": "pdf_source",
        "remove_duplicate_chunks": True,
    }

    try:
        # Prefer custom LCEL chain if available (same pattern as Credit)
        if HAS_CUSTOM_LCEL and state.get("pdf_source"):
            (_, index_chain, rag_chain) = get_sentence_window_rag_chain_from_config(config)

            def build_user_prompt(inputs: dict) -> list:
                context = inputs.get("context", "")
                year_instruction = (
                    f"Extract every variable only for these years: {years}. "
                    "Return one answer object per variable per year. "
                    "Include the year field on every answer. "
                    "Prefer the primary consolidated statements over notes. "
                    "Apply the sign convention of the system prompt."
                    if years else "Extract the most recent period available."
                )
                user_content = (
                    f"Please extract only the following missing variables:\n"
                    f"{get_user_prompt(na_metrics)}\n\n"
                    f"{year_instruction}\n\n"
                    f"Document context:\n{context}"
                )
                return [
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=user_content),
                ]

            # LCEL recovery chain (inspired by Credit chain style)
            recovery_chain = (
                RunnablePassthrough.assign(
                    context=lambda x: x.get("context", "")
                )
                | RunnableLambda(build_user_prompt)
                | structured_llm
            )

            # Build index if needed, then retrieve
            query = " ".join(m.get("variable", "") for m in na_metrics)
            index_result = index_chain.invoke({"pdf_source": state["pdf_source"]})
            # Assume index_chain returns something usable; fall back if needed
            context = ""
            if vectorstore is not None:
                docs = vectorstore.similarity_search(query, k=config["similarity_top_k"])
                context = format_docs(docs)

            response = recovery_chain.invoke({"context": context, "query": query})

        else:
            # Fallback to simple vectorstore path
            if vectorstore is None:
                return {"answers": answers, "errors": errors}
            query = " ".join(m.get("variable", "") for m in na_metrics)
            docs = vectorstore.similarity_search(query, k=config["similarity_top_k"])
            context = format_docs(docs)

            year_instruction = (
                f"Extract every variable only for these years: {years}. "
                "Return one answer object per variable per year. "
                "Include the year field on every answer. "
                "Prefer the primary consolidated statements over notes. "
                "Apply the sign convention of the system prompt."
                if years else "Extract the most recent period available."
            )
            user_content = (
                f"Please extract only the following missing variables:\n"
                f"{get_user_prompt(na_metrics)}\n\n"
                f"{year_instruction}\n\n"
                f"Document context:\n{context}"
            )
            messages = [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_content),
            ]
            response = structured_llm.invoke(messages)

        recovered = []
        for ans in response.answers:
            ans.source_link = build_hyperlink(ans.page_number, source_link)
            recovered.append(ans.model_dump())

        merged = merge_answers(answers, recovered)

        answers_by_year = defaultdict(list)
        for ans in merged:
            year = ans.get("year")
            if year is not None:
                answers_by_year[year].append(ans)

        return {
            "answers": merged,
            "answers_by_year": dict(answers_by_year),
            "errors": errors,
        }

    except Exception as exc:
        errors.append(f"RAG recovery failed: {exc}")
        return {"answers": answers, "errors": errors}