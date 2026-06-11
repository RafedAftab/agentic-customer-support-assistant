from langchain_core.prompts import ChatPromptTemplate


TRIAGE_SYSTEM_PROMPT = """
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
"""


TRIAGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", TRIAGE_SYSTEM_PROMPT),
        (
            "human",
            """
Allowed categories:
Order Tracking, Shipping Delay, Lost Package, Damaged Item, Refund Request,
Return Request, Warranty Claim, Technical Troubleshooting, Payment Issue,
Account Issue, Cancellation Request, General Question, Escalation Required.

Priority rules:
Low: General FAQ, basic account question, simple order tracking.
Medium: Refund request, defective item, shipping delay, warranty claim, return request.
High: Lost package, angry customer, legal threat, payment dispute, high-value order,
repeated failed support, escalation requested.

Company context:
{context}

Customer ticket:
{ticket_text}

Return only valid JSON.
""",
        ),
    ]
)
