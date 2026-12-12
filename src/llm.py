"""Shared Gemini chat model factory.

No sampling params (e.g. temperature) are set here -- left at provider defaults so
behavior is steered through prompting rather than a hardcoded value that could
silently misbehave if the underlying model changes.
"""

from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import GEMINI_MODEL, GOOGLE_API_KEY


def get_model() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=GEMINI_MODEL, google_api_key=GOOGLE_API_KEY)
