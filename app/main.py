"""Application entry point for verifying Milestone 0 setup."""

from app.config import get_logger, get_settings, setup_logging


def main() -> None:
    """Initialize configuration and logging, then report startup status."""
    settings = get_settings()
    setup_logging(settings.log_level)
    logger = get_logger(__name__)

    logger.info("Starting %s in '%s' mode", settings.app_name, settings.app_env)
    logger.info(
        "Configured LLM: provider=%s model=%s",
        settings.llm_provider,
        settings.llm_model,
    )
    logger.info(
        "Configured Embeddings: model=%s device=%s",
        settings.embedding_model,
        settings.embedding_device,
    )


if __name__ == "__main__":
    main()
