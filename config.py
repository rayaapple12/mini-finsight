from pathlib import Path
import os

from dotenv import load_dotenv

# Find the project root directory
PROJECT_ROOT = Path(__file__).resolve().parent

# Load environment variables from the .env file
load_dotenv(PROJECT_ROOT / ".env")

# Project directories
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = DATA_DIR / "reports"
CHROMA_DIR = DATA_DIR / "chroma_db"

# AI model configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "google")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")