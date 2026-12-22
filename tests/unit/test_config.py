from knowledge_assistant.core.config import Settings, settings


def test_default_app_name():
    settings = Settings(_env_file = None)

    assert settings.app_name == "Knowledge Assistant"


def test_default_debug():
    settings = Settings(_env_file=None)
    assert settings.debug is True

def test_default_llm():
    settings = Settings(_env_file= None)

    assert settings.LLM_API_KEY is None