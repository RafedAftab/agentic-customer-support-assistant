from pathlib import Path

from dotenv import load_dotenv


APP_NAME = "AI Customer Support Agent"
COMPANY_NAME = "SwiftCart Electronics"

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data" / "sample_docs"
SAMPLE_TICKETS_PATH = ROOT_DIR / "data" / "sample_tickets" / "sample_tickets.csv"
VECTORSTORE_DIR = ROOT_DIR / "vectorstore" / "chroma"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 5

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4.1-mini"
TEMPERATURE = 0


def load_environment() -> None:
    load_dotenv(ROOT_DIR / ".env")
