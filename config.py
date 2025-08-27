import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Config:
    BASE_DIR = Path(__file__).parent
    UPLOAD_DIR = BASE_DIR / "uploads"
    MODELS_DIR = BASE_DIR / "models_cache"
    TEMPLATES_DIR = BASE_DIR / "templates"

    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
    OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

    DEFAULT_LLM_MODEL = "deepseek/deepseek-r1"
    FALLBACK_LLM_MODEL = "mistralai/mistral-7b-instruct"

    WHISPER_MODEL = "tiny.en"
    TTS_VOICE = "en-US-AriaNeural"

    MAX_QUESTIONS = 10
    SESSION_TIMEOUT = 3600
    MAX_FILE_SIZE = 10 * 1024 * 1024

    CORS_ORIGINS = ["http://localhost:3000", "http://localhost:8080"]

    DATABASE_URL = "sqlite:///./interview_db.sqlite"


config = Config()
