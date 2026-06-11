# AI Customer Support Agent with RAG and Ticket Triage

## Overview

This project is a local, portfolio-ready MVP for an AI customer support assistant. It uses a fake company, SwiftCart Electronics, and demonstrates how RAG can power support answers, ticket triage, escalation detection, and polite draft replies.

The app runs with:

```bash
streamlit run app.py
```

## Features

- Ingests Markdown and text support documents
- Chunks support documents for retrieval
- Builds a local ChromaDB vector database
- Uses OpenAI embeddings and chat models
- Answers customer questions with source citations
- Shows retrieved context for debugging and trust
- Analyzes support tickets
- Classifies ticket category and priority
- Detects missing information
- Decides whether escalation is needed
- Drafts polite support replies
- Includes sample fake company documents and tickets

## Architecture

```text
Support Docs -> Chunking -> Embeddings -> ChromaDB -> Retrieval -> LLM -> Cited Answer / Ticket Triage
```

## Tech Stack

- Python
- Streamlit
- LangChain
- ChromaDB
- OpenAI embeddings and chat model
- pandas
- python-dotenv

## Project Structure

```text
app.py
config.py
requirements.txt
README.md
.env.example
.gitignore
data/
  sample_docs/
  sample_tickets/
src/
  ingestion/
  retrieval/
  agents/
  prompts/
  utils/
vectorstore/
```

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Create `.env` from `.env.example`:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

## How to Run

```bash
streamlit run app.py
```

Then click `Build/Rebuild Index` in the sidebar before asking questions.

## Example Questions

```text
My headphones arrived damaged. Can I get a refund?
```

```text
My package tracking has not updated for 9 business days. What should I do?
```

```text
My charger stopped working after two months. Is it covered by warranty?
```

## Example Ticket Triage

```text
Customer Name: Ahmed Khan
Order ID: SC-10291
Product: SwiftCart AirBeat Headphones
Message:
My headphones arrived yesterday but the left earbud is not working.
I already tried charging them and resetting Bluetooth, but nothing helped.
Can I get a replacement or refund?
```

Expected output includes category, priority, sentiment, summary, missing information, recommended action, escalation decision, draft reply, and sources.

## Screenshots

Portfolio screenshots are included in `screenshots/`:

- `chat_dashboard.png`
- `query_example.png`
- `citations_and_sources.png`
- `ticket_dashboard.png`
- `ticket_generation.png`
- `ticket_response.png`

The local demo video is not tracked in Git because large videos are better hosted on Loom, YouTube, Google Drive, GitHub Releases, or Git LFS.

## Limitations

- Uses fake company data only
- Does not send real emails
- Does not integrate with Zendesk or Freshdesk
- Does not include authentication
- Not intended for production deployment without review and security hardening

## Future Improvements

- Reranking
- Hybrid search
- Human approval workflow
- Email draft integration
- Zendesk/Freshdesk export
- Docker deployment
- Local LLM support with Ollama
- Evaluation dashboard
- User authentication
- Multi-company support
