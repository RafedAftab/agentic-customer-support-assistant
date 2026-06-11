import os
from pathlib import Path

import pandas as pd
import streamlit as st

from config import APP_NAME, COMPANY_NAME, DATA_DIR, SAMPLE_TICKETS_PATH, TOP_K, load_environment
from src.agents.support_chat_agent import answer_customer_question
from src.agents.ticket_triage_agent import analyze_ticket
from src.ingestion.index_builder import build_index, index_exists
from src.ingestion.document_loader import load_support_documents
from src.utils.formatting import MISSING_API_KEY_MESSAGE


load_environment()

st.set_page_config(page_title=APP_NAME, layout="wide")

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "triage_text" not in st.session_state:
    st.session_state.triage_text = ""


def has_api_key() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def show_retrieved_context(retrieved_docs: list[dict]) -> None:
    if not retrieved_docs:
        st.info("No retrieved context to show.")
        return

    for index, doc in enumerate(retrieved_docs, start=1):
        with st.expander(f"Chunk {index}: {doc.get('source', 'unknown')}"):
            st.caption(
                f"Document Type: {doc.get('document_type', 'knowledge_base')} | "
                f"Relevance Score: {float(doc.get('score', 0)):.4f}"
            )
            st.write(doc.get("content", ""))


def read_sample_docs() -> list[Path]:
    if not DATA_DIR.exists():
        return []
    return sorted(path for path in DATA_DIR.iterdir() if path.suffix.lower() in {".md", ".txt"})


st.title(APP_NAME)
st.caption(f"Agentic RAG customer support assistant for {COMPANY_NAME}.")

with st.sidebar:
    st.header(APP_NAME)

    if has_api_key():
        st.success("OpenAI API key loaded.")
    else:
        st.error(MISSING_API_KEY_MESSAGE)

    st.subheader("Knowledge Base")
    doc_files = read_sample_docs()
    st.write(f"Sample docs: **{len(doc_files)}**")
    st.write(f"Vector index: **{'built' if index_exists() else 'not built'}**")

    if st.button("Build/Rebuild Index", type="primary"):
        try:
            with st.spinner("Building ChromaDB index..."):
                result = build_index(reset=True)
            st.success(
                f"Indexed {result['document_count']} documents into "
                f"{result['chunk_count']} chunks."
            )
        except Exception as exc:
            st.error(str(exc))

    st.divider()
    retrieved_k = st.slider("Retrieved chunks", min_value=2, max_value=10, value=TOP_K)
    show_context = st.checkbox("Show retrieved context", value=True)

chat_tab, triage_tab, kb_tab, tickets_tab, about_tab = st.tabs(
    ["Chat", "Ticket Triage", "Knowledge Base", "Sample Tickets", "About"]
)

with chat_tab:
    st.subheader("Customer Question Chat")

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if (
                message["role"] == "assistant"
                and show_context
                and message.get("retrieved_docs")
            ):
                st.markdown(message.get("sources", ""))
                show_retrieved_context(message["retrieved_docs"])

    question = st.chat_input("Ask a customer support question")
    if question:
        st.session_state.chat_messages.append({"role": "user", "content": question})

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Retrieving support docs and drafting answer..."):
                    result = answer_customer_question(question, k=retrieved_k)
                st.write(result["answer"])
                st.markdown(result["sources"])
                if show_context:
                    show_retrieved_context(result["retrieved_docs"])
            except Exception as exc:
                result = {
                    "answer": str(exc),
                    "sources": "Sources: none",
                    "retrieved_docs": [],
                }
                st.error(str(exc))

        st.session_state.chat_messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
                "retrieved_docs": result["retrieved_docs"],
            }
        )

    if st.button("Clear chat history"):
        st.session_state.chat_messages = []
        st.rerun()

with triage_tab:
    st.subheader("Support Ticket Triage")
    st.session_state.triage_text = st.text_area(
        "Paste a customer ticket",
        value=st.session_state.triage_text,
        height=220,
        placeholder=(
            "Customer Name: Ahmed Khan\n"
            "Order ID: SC-10291\n"
            "Product: SwiftCart AirBeat Headphones\n"
            "Message: My headphones arrived damaged..."
        ),
    )

    if st.button("Analyze Ticket", type="primary"):
        try:
            with st.spinner("Retrieving policy context and analyzing ticket..."):
                triage = analyze_ticket(st.session_state.triage_text, k=retrieved_k)

            col1, col2, col3 = st.columns(3)
            col1.metric("Category", triage["category"])
            col2.metric("Priority", triage["priority"])
            col3.metric("Escalation", "Yes" if triage["escalation_needed"] else "No")

            st.markdown("### Sentiment")
            st.write(triage["sentiment"])
            st.markdown("### Summary")
            st.write(triage["summary"])
            st.markdown("### Missing Information")
            missing = triage.get("missing_information", [])
            st.write(", ".join(missing) if missing else "None identified.")
            st.markdown("### Recommended Action")
            st.write(triage["recommended_action"])
            st.markdown("### Reason for Escalation")
            st.write(triage["reason_for_escalation"])
            st.markdown("### Draft Reply")
            st.write(triage["draft_reply"])
            st.markdown("### Sources")
            st.markdown(triage["sources"])

            if "raw_response" in triage:
                st.warning("JSON parsing failed. Showing safe fallback plus raw model response.")
                st.code(triage["raw_response"])

            if show_context:
                show_retrieved_context(triage["retrieved_docs"])
        except Exception as exc:
            st.error(str(exc))

with kb_tab:
    st.subheader("Knowledge Base")
    st.write(f"Sample documents are stored in `{DATA_DIR}`.")

    try:
        docs = load_support_documents()
        st.write(f"Loaded support documents: **{len(docs)}**")
    except Exception as exc:
        docs = []
        st.error(str(exc))

    for path in doc_files:
        with st.expander(path.name):
            st.write(path.read_text(encoding="utf-8"))

    if st.button("Rebuild Knowledge Base Index"):
        try:
            result = build_index(reset=True)
            st.success(
                f"Indexed {result['document_count']} documents into "
                f"{result['chunk_count']} chunks."
            )
        except Exception as exc:
            st.error(str(exc))

with tickets_tab:
    st.subheader("Sample Tickets")

    if not SAMPLE_TICKETS_PATH.exists():
        st.error(f"Missing sample tickets CSV: {SAMPLE_TICKETS_PATH}")
    else:
        tickets = pd.read_csv(SAMPLE_TICKETS_PATH)
        st.dataframe(tickets, width="stretch")

        selected_id = st.selectbox("Select a sample ticket", tickets["ticket_id"].tolist())
        selected = tickets[tickets["ticket_id"] == selected_id].iloc[0]
        ticket_text = (
            f"Customer Name: {selected['customer_name']}\n"
            f"Order ID: {selected['order_id']}\n"
            f"Product: {selected['product']}\n"
            f"Message:\n{selected['message']}"
        )
        st.text_area("Selected ticket text", value=ticket_text, height=180)

        if st.button("Use this ticket in triage"):
            st.session_state.triage_text = ticket_text
            st.success("Ticket copied to the Ticket Triage tab.")

with about_tab:
    st.subheader("About This Project")
    st.write(
        "This app is a local MVP for AI-assisted customer support. It combines "
        "retrieval-augmented generation with ticket triage to answer customer "
        "questions, cite support documents, detect escalation cases, and draft "
        "polite replies."
    )

    st.markdown("### Architecture")
    st.code(
        "Support Docs -> Chunking -> Embeddings -> ChromaDB -> Retrieval -> "
        "LLM -> Cited Answer / Ticket Triage"
    )

    st.markdown("### Tech Stack")
    st.write("Python, Streamlit, LangChain, ChromaDB, OpenAI, pandas, pydantic")

    st.markdown("### Limitations")
    st.write(
        "- Fake sample company data only\n"
        "- No real email sending or helpdesk integration\n"
        "- No authentication or production deployment\n"
        "- LLM output should be reviewed before sending to customers"
    )

    st.markdown("### Future Improvements")
    st.write(
        "- Reranking\n"
        "- Hybrid search\n"
        "- Human approval workflow\n"
        "- Email draft integration\n"
        "- Zendesk/Freshdesk export\n"
        "- Docker deployment\n"
        "- Local LLM support with Ollama\n"
        "- Evaluation dashboard\n"
        "- User authentication\n"
        "- Multi-company support"
    )
