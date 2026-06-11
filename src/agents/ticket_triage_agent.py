import json
import re

from langchain_openai import ChatOpenAI

from config import CHAT_MODEL, TEMPERATURE, TOP_K
from src.prompts.triage_prompts import TRIAGE_PROMPT
from src.retrieval.retriever import retrieve_context
from src.utils.citations import format_sources
from src.utils.formatting import ensure_openai_api_key


FALLBACK_TRIAGE = {
    "category": "Escalation Required",
    "priority": "High",
    "sentiment": "Unknown",
    "summary": "The ticket could not be parsed into structured triage output.",
    "missing_information": [],
    "recommended_action": "Ask a human support agent to review the ticket.",
    "escalation_needed": True,
    "reason_for_escalation": "JSON parsing failed or the model response was invalid.",
    "draft_reply": (
        "Thanks for contacting SwiftCart Electronics. A support specialist should "
        "review this case to make sure we handle it correctly."
    ),
}


def analyze_ticket(ticket_text: str, k: int = TOP_K) -> dict:
    ensure_openai_api_key()
    if not ticket_text.strip():
        result = FALLBACK_TRIAGE.copy()
        result["summary"] = "No ticket text was provided."
        result["reason_for_escalation"] = "Empty ticket text."
        result["sources"] = "Sources: none"
        result["retrieved_docs"] = []
        return result

    context, retrieved_docs = retrieve_context(ticket_text, k=k)
    sources = format_sources(retrieved_docs)

    llm = ChatOpenAI(model=CHAT_MODEL, temperature=TEMPERATURE)
    chain = TRIAGE_PROMPT | llm
    response = chain.invoke(
        {
            "context": context,
            "ticket_text": ticket_text,
        }
    )

    parsed = parse_json_response(response.content)
    if parsed is None:
        parsed = FALLBACK_TRIAGE.copy()
        parsed["raw_response"] = response.content

    parsed = normalize_triage(parsed)
    parsed["sources"] = sources
    parsed["retrieved_docs"] = retrieved_docs
    return parsed


def parse_json_response(text: str) -> dict | None:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None


def normalize_triage(data: dict) -> dict:
    result = FALLBACK_TRIAGE.copy()
    result.update(data)

    if result["priority"] not in {"Low", "Medium", "High"}:
        result["priority"] = "High" if result.get("escalation_needed") else "Medium"

    if not isinstance(result.get("missing_information"), list):
        value = result.get("missing_information")
        result["missing_information"] = [value] if value else []

    result["escalation_needed"] = bool(result.get("escalation_needed"))
    return result
