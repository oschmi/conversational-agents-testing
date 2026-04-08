from pydantic_settings import BaseSettings, SettingsConfigDict


class BDDSettings(BaseSettings):
    agent_base_url: str = "http://localhost:11434"
    agent_model: str = "gemma4:e4b"

    deepeval_judge_base_url: str = "http://localhost:11434"
    deepeval_judge_model: str = "gemma4:e4b"

    langfuse_judge_base_url: str = "http://localhost:11434"
    langfuse_judge_model: str = "gemma4:e4b"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = ""

    default_score_threshold: float = 0.7

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_host and self.langfuse_public_key and self.langfuse_secret_key)
