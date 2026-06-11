from langchain_openai import ChatOpenAI

from config import CHAT_MODEL, TEMPERATURE, TOP_K
from src.prompts.support_prompts import SUPPORT_PROMPT
from src.retrieval.retriever import retrieve_context
from src.utils.citations import format_sources
from src.utils.formatting import ensure_openai_api_key


def answer_customer_question(question: str, k: int = TOP_K) -> dict:
    ensure_openai_api_key()
    if not question.strip():
        return {
            "answer": "Please enter a customer question.",
            "sources": "Sources: none",
            "retrieved_docs": [],
        }

    context, retrieved_docs = retrieve_context(question, k=k)
    sources = format_sources(retrieved_docs)

    llm = ChatOpenAI(model=CHAT_MODEL, temperature=TEMPERATURE)
    chain = SUPPORT_PROMPT | llm
    response = chain.invoke(
        {
            "context": context,
            "question": question,
            "sources": sources,
        }
    )

    return {
        "answer": response.content,
        "sources": sources,
        "retrieved_docs": retrieved_docs,
    }
