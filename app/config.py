import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

APP_TITLE = "Google Drive AI Chatbot"
UPLOAD_TYPES = [
    "png",
    "jpg",
    "jpeg",
    "webp",
    "gif",
    "pdf",
    "txt",
    "md",
    "csv",
    "json",
    "doc",
    "docx",
]

CREDENTIALS_FILE = BASE_DIR / "credentials.json"
TOKEN_FILE = BASE_DIR / "token.json"

KILO_CHAT_COMPLETIONS_URL = os.getenv(
    "KILO_API_BASE",
    "https://api.kilo.ai/api/gateway/chat/completions",
)
DEFAULT_KILO_MODEL = os.getenv(
    "KILO_MODEL",
    "anthropic/claude-sonnet-4.5",
)

CHROMA_DIR = Path(os.getenv("CHROMA_DIR", str(BASE_DIR / ".chroma"))).resolve()
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "drive_files")
CLIP_MODEL_NAME = os.getenv("CLIP_MODEL_NAME", "clip-ViT-B-32")


def get_required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"{name} must be set in the environment.")
    return value
