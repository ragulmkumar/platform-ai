import os
import tomllib
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


def _load_toml() -> dict:
    config_path = os.getenv("PLATFORM_AI_CONFIG", "").strip()
    candidates = [Path(config_path)] if config_path else [
        Path("/etc/platform-ai/platform-ai.toml"),
        Path("etc/platform-ai.toml"),
    ]
    for path in candidates:
        if path.is_file():
            with path.open("rb") as f:
                return tomllib.load(f)
    return {}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    port: int = 8040
    docs_dir: str = "../platform-docs/docs"
    cors_origins: str = "http://localhost:5173,http://localhost:8020"

    llm_priority: str = "groq,gemini"

    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    @classmethod
    def from_toml_and_env(cls) -> "Settings":
        raw = _load_toml()
        server = raw.get("server", {})
        llm = raw.get("llm", {})
        groq = raw.get("groq", {})
        gemini = raw.get("gemini", {})

        cors = server.get("cors_origins")
        if isinstance(cors, list):
            cors = ",".join(cors)

        priority = llm.get("priority")
        if isinstance(priority, list):
            priority = ",".join(priority)

        overrides = {
            "port": server.get("port"),
            "docs_dir": server.get("docs_dir"),
            "cors_origins": cors,
            "llm_priority": priority,
            "groq_api_key": groq.get("api_key"),
            "groq_model": groq.get("model"),
            "gemini_api_key": gemini.get("api_key"),
            "gemini_model": gemini.get("model"),
        }
        cleaned = {k: v for k, v in overrides.items() if v is not None}
        # Env vars take precedence over TOML values if explicitly set
        env_settings = cls()
        for field_name in cleaned:
            if field_name.upper() in os.environ:
                cleaned[field_name] = getattr(env_settings, field_name)
        return cls(**cleaned)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def provider_order(self) -> list[str]:
        return [p.strip().lower() for p in self.llm_priority.split(",") if p.strip()]


settings = Settings.from_toml_and_env()
