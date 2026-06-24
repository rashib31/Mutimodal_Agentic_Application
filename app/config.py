from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str = ""
    openai_model: str = "gpt-4o"
    openai_transcribe_model: str = "whisper-1"
    max_iterations: int = 10
    max_file_mb: int = 25


@lru_cache
def get_settings() -> Settings:
    return Settings()
