from langchain_core.prompts import ChatPromptTemplate


SUPPORT_SYSTEM_PROMPT = """
You are a customer support assistant for SwiftCart Electronics.

Answer customer questions using only the provided knowledge-base context.

Rules:
- Do not invent company policies.
- Do not promise refunds, replacements, or compensation unless supported by the context.
- If the answer is not available in the context, say that a human support agent should review the case.
- Be polite, concise, and helpful.
- Ask for missing information when needed.
- Include sources used.
"""


SUPPORT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SUPPORT_SYSTEM_PROMPT),
        (
            "human",
            """
Knowledge-base context:
{context}

Customer question:
{question}

Sources:
{sources}

Write the answer.
""",
        ),
    ]
)
