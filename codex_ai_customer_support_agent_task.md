# Codex Task: Build an AI Customer Support Agent with RAG and Ticket Triage

## Role

You are Codex acting as a senior Python engineer. Build a complete, runnable MVP for an **AI Customer Support Agent**.

The project should be clean, modular, and portfolio-ready. Prioritize working functionality over over-engineering.

---

## Project Goal

Build a Streamlit-based AI customer support application that can:

1. Ingest company support documents.
2. Build a local vector database using ChromaDB.
3. Answer customer questions using RAG.
4. Show source-grounded citations.
5. Show retrieved context for debugging/trust.
6. Analyze support tickets.
7. Classify ticket category and priority.
8. Detect missing information.
9. Decide whether escalation is needed.
10. Draft a polite customer support reply.

The final project should run locally using:

```bash
streamlit run app.py
```

---

## Important Implementation Rules

- Use Python.
- Use Streamlit for the UI.
- Use LangChain for document loading, splitting, retrieval, and LLM calls.
- Use ChromaDB as the local vector database.
- Use OpenAI embeddings and OpenAI chat model.
- Use `.env` for the OpenAI API key.
- Do not hardcode API keys.
- Use sample fake company documents, not real private company data.
- Make the app work end-to-end.
- Keep the code easy to understand.
- Add useful comments where needed.
- Avoid unnecessary complexity.
- If a feature is optional, build the MVP first.

---

## Tech Stack

Use these packages:

```text
streamlit
langchain
langchain-community
langchain-openai
langchain-chroma
chromadb
openai
python-dotenv
pandas
pydantic
```

Create a `requirements.txt` with these dependencies.

---

## Target Folder Structure

Create this project structure:

```text
ai-customer-support-agent/
│
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
│
├── data/
│   ├── sample_docs/
│   │   ├── faq.md
│   │   ├── refund_policy.md
│   │   ├── shipping_policy.md
│   │   ├── warranty_policy.md
│   │   ├── troubleshooting_guide.md
│   │   ├── product_catalog.md
│   │   ├── escalation_policy.md
│   │   └── support_response_style_guide.md
│   │
│   └── sample_tickets/
│       └── sample_tickets.csv
│
├── vectorstore/
│   └── chroma/
│
└── src/
    ├── __init__.py
    │
    ├── ingestion/
    │   ├── __init__.py
    │   ├── document_loader.py
    │   └── index_builder.py
    │
    ├── retrieval/
    │   ├── __init__.py
    │   └── retriever.py
    │
    ├── agents/
    │   ├── __init__.py
    │   ├── support_chat_agent.py
    │   └── ticket_triage_agent.py
    │
    ├── prompts/
    │   ├── __init__.py
    │   ├── support_prompts.py
    │   └── triage_prompts.py
    │
    └── utils/
        ├── __init__.py
        ├── citations.py
        └── formatting.py
```

If you want to simplify the structure slightly, that is acceptable, but keep the project modular.

---

## Environment Variables

Create `.env.example`:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

The real `.env` file should not be committed.

Create `.gitignore`:

```gitignore
.env
vectorstore/
__pycache__/
*.pyc
.DS_Store
.streamlit/secrets.toml
```

---

## Configuration

Create `config.py`.

It should include:

```python
APP_NAME = "AI Customer Support Agent"
COMPANY_NAME = "SwiftCart Electronics"

DATA_DIR = "data/sample_docs"
VECTORSTORE_DIR = "vectorstore/chroma"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 5

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4.1-mini"
TEMPERATURE = 0
```

If the exact model is unavailable, keep the variable easy to change.

---

## Fake Company Context

The fake company is:

```text
SwiftCart Electronics
```

It sells:

```text
Bluetooth headphones
Smartwatches
USB-C chargers
Bluetooth speakers
Wireless keyboards
Laptop stands
```

Create realistic Markdown documents in `data/sample_docs/`.

The documents should contain enough detail for the RAG system to answer questions.

---

## Required Sample Documents

### 1. `faq.md`

Include information about:

- Tracking an order
- Cancelling an order
- Updating shipping address
- Contacting support
- Creating an account
- Resetting password

### 2. `refund_policy.md`

Include information about:

- 30-day refund window
- Damaged items
- Opened item rules
- Refund processing time
- Non-refundable conditions
- Proof required for refund

Example policy idea:

```text
Customers may request a refund within 30 days of delivery.
Damaged items must be reported within 7 days of delivery.
Photos or videos may be required for damaged item claims.
Refunds are processed within 5–10 business days after approval.
```

### 3. `shipping_policy.md`

Include information about:

- Standard shipping
- Express shipping
- International shipping
- Lost packages
- Delayed packages
- Address changes

Example:

```text
Standard shipping usually takes 3–5 business days.
Express shipping usually takes 1–2 business days.
A package is considered potentially lost if tracking has not updated for 7 business days.
```

### 4. `warranty_policy.md`

Include information about:

- 12-month limited warranty
- Covered defects
- Excluded damage
- Replacement rules
- Proof of purchase
- Warranty claim process

### 5. `troubleshooting_guide.md`

Include troubleshooting steps for:

- Bluetooth headphones not pairing
- Headphones not charging
- Speaker distorted sound
- Smartwatch not syncing
- Wireless keyboard not connecting
- USB-C charger not working

### 6. `product_catalog.md`

Include simple product descriptions for:

- SwiftCart AirBeat Headphones
- SwiftCart FitTime Smartwatch
- SwiftCart PowerGo USB-C Charger
- SwiftCart BoomBox Speaker
- SwiftCart KeyPro Wireless Keyboard
- SwiftCart ErgoStand Laptop Stand

### 7. `escalation_policy.md`

Include rules for escalation.

Escalate when:

- Customer threatens legal action
- Customer mentions chargeback/payment dispute
- Customer is abusive or extremely angry
- Customer has contacted support multiple times for same issue
- Order value is above $300
- Refund eligibility is unclear
- The knowledge base does not contain enough information
- Sensitive personal data is involved

### 8. `support_response_style_guide.md`

Include rules for writing replies:

- Be polite
- Be concise
- Acknowledge the issue
- Do not overpromise
- Ask for missing information
- Mention escalation when needed
- Do not invent policies
- Use simple language

---

## Sample Tickets CSV

Create `data/sample_tickets/sample_tickets.csv`.

Columns:

```text
ticket_id,customer_name,order_id,product,message,expected_category,expected_priority
```

Add at least 8 sample tickets.

Example rows:

```csv
ticket_id,customer_name,order_id,product,message,expected_category,expected_priority
TCK-001,Ahmed Khan,SC-10291,AirBeat Headphones,"My headphones arrived yesterday but the left earbud is not working. Can I get a replacement or refund?",Damaged Item,Medium
TCK-002,Sarah Lee,SC-10444,PowerGo Charger,"My charger stopped working after two months. Is it covered by warranty?",Warranty Claim,Medium
TCK-003,Omar Ali,SC-10777,BoomBox Speaker,"My package tracking has not updated for 9 business days and I never received it.",Lost Package,High
TCK-004,Emma Brown,SC-10991,FitTime Smartwatch,"I want to sue your company. Nobody is helping me with my refund.",Escalation Required,High
```

---

## RAG Ingestion Requirements

Implement `src/ingestion/document_loader.py`.

It should:

1. Load `.md` and `.txt` files from `data/sample_docs/`.
2. Attach metadata to each document:
   - `source`
   - `document_type`
   - `company`
3. Return LangChain `Document` objects.

Metadata example:

```python
{
    "source": "refund_policy.md",
    "document_type": "policy",
    "company": "SwiftCart Electronics"
}
```

Implement `src/ingestion/index_builder.py`.

It should:

1. Load documents.
2. Split documents using `RecursiveCharacterTextSplitter`.
3. Create embeddings using `OpenAIEmbeddings`.
4. Store chunks in ChromaDB.
5. Persist the vectorstore.
6. Provide a `build_index()` function.

---

## Retrieval Requirements

Implement `src/retrieval/retriever.py`.

It should provide:

```python
def get_vectorstore():
    ...
```

```python
def retrieve_context(query: str, k: int = TOP_K):
    ...
```

The retrieved context should include:

- chunk text
- source filename
- document type
- relevance score if available

Return both:

```python
context_text
retrieved_docs
```

---

## Citation Requirements

Implement `src/utils/citations.py`.

Add helper functions:

```python
def format_sources(docs) -> str:
    ...
```

Expected output:

```text
Sources:
- refund_policy.md
- warranty_policy.md
```

Avoid duplicate sources.

---

## Support Chat Agent

Implement `src/agents/support_chat_agent.py`.

It should expose:

```python
def answer_customer_question(question: str, k: int = 5) -> dict:
    ...
```

Return a dictionary:

```python
{
    "answer": "...",
    "sources": "...",
    "retrieved_docs": [...]
}
```

Use this system prompt:

```text
You are a customer support assistant for SwiftCart Electronics.

Answer customer questions using only the provided knowledge-base context.

Rules:
- Do not invent company policies.
- Do not promise refunds, replacements, or compensation unless supported by the context.
- If the answer is not available in the context, say that a human support agent should review the case.
- Be polite, concise, and helpful.
- Ask for missing information when needed.
- Include sources used.
```

Prompt template:

```text
Knowledge-base context:
{context}

Customer question:
{question}

Write the answer.
```

---

## Ticket Triage Agent

Implement `src/agents/ticket_triage_agent.py`.

It should expose:

```python
def analyze_ticket(ticket_text: str, k: int = 5) -> dict:
    ...
```

It should retrieve relevant context based on the ticket text.

It should return a structured dictionary:

```python
{
    "category": "...",
    "priority": "Low | Medium | High",
    "sentiment": "...",
    "summary": "...",
    "missing_information": ["..."],
    "recommended_action": "...",
    "escalation_needed": true,
    "reason_for_escalation": "...",
    "draft_reply": "...",
    "sources": "...",
    "retrieved_docs": [...]
}
```

Use structured JSON output from the LLM if possible.

If JSON parsing fails, return a safe fallback dictionary with the raw response.

### Ticket Categories

Use only these categories:

```text
Order Tracking
Shipping Delay
Lost Package
Damaged Item
Refund Request
Return Request
Warranty Claim
Technical Troubleshooting
Payment Issue
Account Issue
Cancellation Request
General Question
Escalation Required
```

### Priority Rules

```text
Low:
- General FAQ
- Basic account question
- Simple order tracking

Medium:
- Refund request
- Defective item
- Shipping delay
- Warranty claim
- Return request

High:
- Lost package
- Angry customer
- Legal threat
- Payment dispute
- High-value order
- Repeated failed support
- Escalation requested
```

### Escalation Rules

Escalate when:

```text
- Customer mentions legal action
- Customer mentions chargeback or payment dispute
- Customer is extremely angry or abusive
- Customer has contacted support multiple times
- Order value is high
- Policy is unclear
- Knowledge base context is insufficient
- Issue requires manual refund approval
```

Use this system prompt:

```text
You are a support ticket triage agent for SwiftCart Electronics.

Analyze the customer ticket using only the provided company context.

Return valid JSON with these keys:
category, priority, sentiment, summary, missing_information, recommended_action,
escalation_needed, reason_for_escalation, draft_reply.

Rules:
- Do not invent policies.
- Use only the allowed categories.
- Priority must be Low, Medium, or High.
- escalation_needed must be true or false.
- If the context is insufficient, recommend escalation.
- The draft reply must be polite, concise, and must not overpromise.
```

---

## Streamlit UI Requirements

Implement `app.py` with a polished but simple Streamlit interface.

### Sidebar

Include:

- App name
- Knowledge base status
- Button: `Build/Rebuild Index`
- Slider: `Retrieved chunks`, min 2, max 10, default 5
- Checkbox: `Show retrieved context`

### Main Layout

Use tabs:

```text
Chat
Ticket Triage
Knowledge Base
Sample Tickets
About
```

---

## Streamlit Tab 1: Chat

Elements:

- Chat-style interface using `st.chat_message`
- Text input using `st.chat_input`
- Chat history using `st.session_state`
- On question:
  - call `answer_customer_question`
  - display answer
  - display sources
  - optionally display retrieved chunks in an expander

Example user question:

```text
My headphones arrived damaged. Can I get a refund?
```

---

## Streamlit Tab 2: Ticket Triage

Elements:

- Text area for customer ticket
- Button: `Analyze Ticket`
- Display output using cards/sections:
  - Category
  - Priority
  - Sentiment
  - Summary
  - Missing information
  - Recommended action
  - Escalation needed
  - Reason for escalation
  - Draft reply
  - Sources
- Optionally show retrieved context in expander

Example ticket:

```text
Customer Name: Ahmed Khan
Order ID: SC-10291
Product: SwiftCart AirBeat Headphones
Message:
My headphones arrived yesterday but the left earbud is not working.
I already tried charging them and resetting Bluetooth, but nothing helped.
Can I get a replacement or refund?
```

---

## Streamlit Tab 3: Knowledge Base

Elements:

- List sample documents in `data/sample_docs/`
- Show number of documents
- Show file names
- Button to rebuild index
- Explain where sample documents are stored

---

## Streamlit Tab 4: Sample Tickets

Elements:

- Load `data/sample_tickets/sample_tickets.csv`
- Display as dataframe
- Allow user to select a sample ticket
- Button to send selected ticket to triage or copy into text area if easier

A simple implementation is acceptable.

---

## Streamlit Tab 5: About

Include:

- What the app does
- Architecture
- Tech stack
- Limitations
- Future improvements

Architecture text:

```text
Support Docs → Chunking → Embeddings → ChromaDB → Retrieval → LLM → Cited Answer / Ticket Triage
```

---

## Retrieved Context Display

When `Show retrieved context` is enabled, show each retrieved chunk in an expander.

For each chunk display:

```text
Source: refund_policy.md
Document Type: policy
Content:
...
```

---

## Error Handling

Add clean error messages for:

- Missing OpenAI API key
- Empty knowledge base
- Vectorstore not built yet
- Empty user question
- JSON parse failure in ticket triage
- Missing sample tickets CSV

If API key is missing, show:

```text
OPENAI_API_KEY is missing. Create a .env file based on .env.example.
```

---

## README Requirements

Create a strong `README.md`.

It should include:

```text
# AI Customer Support Agent with RAG and Ticket Triage

## Overview
## Features
## Architecture
## Tech Stack
## Project Structure
## Setup
## How to Run
## Example Questions
## Example Ticket Triage
## Screenshots
## Limitations
## Future Improvements
```

### README Setup Section

Include:

```bash
pip install -r requirements.txt
```

Create `.env`:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

Run:

```bash
streamlit run app.py
```

---

## Minimum Working Behavior

The final app must support this flow:

1. User runs:

```bash
streamlit run app.py
```

2. User clicks `Build/Rebuild Index`.

3. User asks in Chat:

```text
My headphones arrived damaged. Can I get a refund?
```

4. App answers using refund/warranty policy and shows sources.

5. User opens Ticket Triage tab.

6. User pastes a customer ticket.

7. App returns:
   - category
   - priority
   - sentiment
   - summary
   - missing information
   - recommended action
   - escalation decision
   - draft reply
   - sources

---

## Suggested Implementation Order

Build in this order:

1. Create folder structure.
2. Create sample documents.
3. Create `requirements.txt`, `.env.example`, `.gitignore`.
4. Create `config.py`.
5. Implement document loading.
6. Implement index building.
7. Implement retrieval.
8. Implement citations helper.
9. Implement support chat agent.
10. Implement ticket triage agent.
11. Implement Streamlit UI.
12. Add README.
13. Run and fix errors.
14. Ensure the app works from a fresh clone.

---

## Acceptance Criteria

The task is complete when:

- `streamlit run app.py` launches successfully.
- Sample documents exist and are meaningful.
- The vector index can be built from the UI.
- The chatbot answers support questions from the documents.
- Answers include sources.
- Ticket triage returns structured output.
- Escalation is triggered for legal threat/payment dispute/unclear policy.
- Retrieved context can be viewed.
- README explains setup and usage.
- No API keys or private data are committed.

---

## Do Not Build Yet

Do not build advanced integrations in the MVP:

- No real email sending.
- No Zendesk API.
- No authentication.
- No database server.
- No production deployment.
- No payment system.
- No real customer data.

Mention these only as future improvements.

---

## Future Improvements

Add these to README as future work:

```text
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
```

---

## Final Notes for Codex

Prioritize a clean, working MVP.

Make the project easy to run and easy to understand.

Use fake but realistic data.

Keep the UI polished enough for screenshots and a demo video.

The end result should be suitable for a GitHub portfolio and Upwork portfolio.
