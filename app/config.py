"""运行配置：全部来自环境变量 / .env，代码里不出现任何密钥。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """应用配置（pydantic-settings 自动读 .env + 环境变量，环境变量优先）。"""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "驾驶疲劳风险处置 Agent"
    version: str = "1.0.0"
    app_port: int = 8001

    database_url: str = f"sqlite:///{(BASE_DIR / 'data' / 'fatigue.db').as_posix()}"
    event_bus: str = "memory"
    redis_url: str = ""
    scheduler_enabled: bool = True
    scheduler_interval_seconds: float = 5.0
    late_compensation_interval_seconds: float = 30.0
    late_threshold_seconds: int = 60

    llm_enabled: bool = False
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    llm_timeout_seconds: float = 40.0
    llm_max_retries: int = 0

    embedding_enabled: bool = False
    embedding_url: str = ""
    embedding_model: str = "bge-m3"

    knowledge_dir: Path = BASE_DIR / "config" / "knowledge"
    fixture_dir: Path = BASE_DIR / "data" / "fixtures"
    rules_path: Path = BASE_DIR / "config" / "risk_rules.yaml"
    tool_manifest_path: Path = BASE_DIR / "config" / "tool_manifest.json"
    service_areas_path: Path = BASE_DIR / "config" / "service_areas.json"

    log_level: str = "INFO"

    @property
    def llm_active(self) -> bool:
        """开了 LLM_ENABLED 且有 key 才真调模型，否则 offline 规则模式。"""
        return bool(self.llm_enabled and self.llm_api_key)

    @property
    def llm_mode(self) -> str:
        return "deepseek" if self.llm_active else "offline"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    """测试里覆盖环境变量后清缓存。"""
    get_settings.cache_clear()
