"""Configurable LLM factory supporting free-tier Gemini and Groq APIs."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from app.config import Settings


def has_configured_api_key(settings: Settings) -> bool:
    """Return True if the active provider has a non-empty API key in settings."""
    if settings.llm_provider == "gemini":
        return bool(settings.gemini_api_key and settings.gemini_api_key.get_secret_value().strip())
    if settings.llm_provider == "groq":
        return bool(settings.groq_api_key and settings.groq_api_key.get_secret_value().strip())
    return False


def create_chat_model(
    settings: Settings,
    provider_override: str | None = None,
    api_key_override: str | None = None,
) -> BaseChatModel:
    """Instantiate the configured chat model without hardcoding provider logic."""
    provider = provider_override or settings.llm_provider

    if provider == "gemini":
        key = (api_key_override or "").strip() or (
            settings.gemini_api_key.get_secret_value().strip()
            if settings.gemini_api_key
            else ""
        )
        if not key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Add it to .env or paste your free Google AI Studio key in the sidebar."
            )
        model = settings.llm_model if settings.llm_provider == "gemini" else "gemini-2.5-flash"
        return ChatGoogleGenerativeAI(
            model=model,
            temperature=settings.llm_temperature,
            google_api_key=key,
        )

    if provider == "groq":
        key = (api_key_override or "").strip() or (
            settings.groq_api_key.get_secret_value().strip()
            if settings.groq_api_key
            else ""
        )
        if not key:
            raise ValueError(
                "GROQ_API_KEY is missing. Add it to .env or paste your free Groq key in the sidebar."
            )
        model = settings.llm_model if settings.llm_provider == "groq" else "llama-3.3-70b-versatile"
        return ChatGroq(
            model=model,
            temperature=settings.llm_temperature,
            api_key=key,
        )

    raise ValueError(f"Unsupported LLM provider: {provider}")
