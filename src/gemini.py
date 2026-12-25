"""
gemini.py - Creates the Gemini client when it is needed, so a key pasted in the
sidebar after startup is used.
"""

import os
from google import genai


def get_client() -> genai.Client:
    return genai.Client(api_key=os.environ.get("GEMINI_API_KEY", ""))
