"""Configurable LLM factory supporting free-tier Gemini and Groq APIs."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from app.config import Settings


def create_chat_model(settings: Settings) -> BaseChatModel:
    """Instantiate the configured chat model without hardcoding provider logic."""
    if settings.llm_provider == "gemini":
        if not settings.gemini_api_key or not settings.gemini_api_key.get_secret_value():
            raise ValueError(
                "GEMINI_API_KEY is missing. Add your free Google AI Studio key to .env."
            )
        return ChatGoogleGenerativeAI(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            google_api_key=settings.gemini_api_key.get_secret_value(),
        )

    if settings.llm_provider == "groq":
        if not settings.groq_api_key or not settings.groq_api_key.get_secret_value():
            raise ValueError(
                "GROQ_API_KEY is missing. Add your free Groq API key to .env."
            )
        return ChatGroq(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            api_key=settings.groq_api_key.get_secret_value(),
        )

    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")
