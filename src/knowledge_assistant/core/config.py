from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_name: str = "Knowledge Assistant"
    app_env: str = "development"
    debug: bool = True
    POSTGRES_DB: str = "knowledge_assistant"
    POSTGRES_USER: str = "eka_user"
    POSTGRES_PASSWORD: SecretStr = SecretStr("")
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432

    LLM_PROVIDER: str | None = None
    LLM_MODEL: str | None = None
    LLM_API_KEY: SecretStr | None = None
    API_BEARER_TOKEN: SecretStr | None = None
    CORS_ORIGINS: list[str] = Field(default_factory=list)
    DOCUMENT_ALLOWED_SOURCES: list[str] = Field(default_factory=list)

    database_url: SecretStr | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_production_security(self):
        if self.app_env.lower() == "production":
            if self.debug:
                raise ValueError("DEBUG must be false in production")
            if (
                not self.database_url
                or not self.database_url.get_secret_value()
            ) and not self.POSTGRES_PASSWORD.get_secret_value():
                raise ValueError("POSTGRES_PASSWORD is required in production")
            if not self.API_BEARER_TOKEN or not self.API_BEARER_TOKEN.get_secret_value():
                raise ValueError("API_BEARER_TOKEN is required in production")
            if not self.DOCUMENT_ALLOWED_SOURCES:
                raise ValueError("DOCUMENT_ALLOWED_SOURCES is required in production")
        return self

    @property
    def DATABASE_URL(self) -> str:
        if self.database_url and self.database_url.get_secret_value():
            return self.database_url.get_secret_value()
        from urllib.parse import quote_plus

        password = quote_plus(self.POSTGRES_PASSWORD.get_secret_value())
        return (
            f"postgresql://{self.POSTGRES_USER}:{password}@{self.POSTGRES_HOST}:"
            f"{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )


settings = Settings()
