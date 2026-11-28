"""Settings read from the environment (.env)."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "auto")
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "auto")
    gemini_embed_model: str = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
    whisper_model: str = os.getenv("WHISPER_MODEL", "small.en")
    whisper_device: str = os.getenv("WHISPER_DEVICE", "cpu")
    whisper_compute: str = os.getenv("WHISPER_COMPUTE", "int8")
    piper_voice: str = os.getenv("PIPER_VOICE", "models/en_US-lessac-medium.onnx")
    max_repairs: int = int(os.getenv("MAX_REPAIRS", "2"))
    row_limit: int = int(os.getenv("ROW_LIMIT", "1000"))
    query_timeout_s: int = int(os.getenv("QUERY_TIMEOUT_S", "15"))


settings = Settings()
