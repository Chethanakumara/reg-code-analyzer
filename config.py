# config.py (Lines 1–8)

import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
FAISS_DIR = "faiss_index"
