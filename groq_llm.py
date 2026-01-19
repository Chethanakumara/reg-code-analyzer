# groq_llm.py (Lines 1–40)

from groq import Groq # pyright: ignore[reportMissingImports]
from config import GROQ_API_KEY

def get_groq_llm():
    """
    Creates and returns Groq client
    """
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY not found in environment")

    client = Groq(api_key=GROQ_API_KEY)
    return client
