from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional


def load_dotenv(env_path: Optional[Path] = None) -> Dict[str, str]:
    """Load key=value pairs from a .env file into os.environ (without overwriting existing vars)."""
    loaded: Dict[str, str] = {}
    if env_path is None:
        env_path = Path.cwd() / ".env"
    if not env_path.is_file():
        return loaded
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        loaded[k] = v
        os.environ.setdefault(k, v)
    return loaded


@dataclass
class MaterialsRAGConfig:
    """Unified runtime configuration for MaterialsRAG offline & online pipelines."""

    api_key: str
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_model: str = "qwen-plus"
    embedding_model: str = "text-embedding-v4"
    temperature: float = 0.0
    timeout: float = 120.0

    # DVA v2 online hyperparameters (zero static global hubs)
    precedent_papers: int = 15
    show_papers: int = 5
    max_reused_cards: int = 8
    max_tier2_cards: int = 2
    tier2_min_sim: float = 0.62
    lineage_rollup_weight: float = 0.7
    top_k: int = 10

    @classmethod
    def from_env(cls, env_file: Optional[Path] = None, **overrides) -> "MaterialsRAGConfig":
        if env_file is not None:
            load_dotenv(env_file)
        else:
            load_dotenv(Path.cwd() / ".env")

        api_key = (
            overrides.pop("api_key", None)
            or os.environ.get("QWEN_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        )
        if not api_key:
            raise ValueError(
                "API key not found. Set QWEN_API_KEY (or OPENAI_API_KEY) in environment or .env file."
            )
        base_url = (
            overrides.pop("base_url", None)
            or os.environ.get("QWEN_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        llm_model = (
            overrides.pop("llm_model", None)
            or os.environ.get("QWEN_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or "qwen-plus"
        )
        embedding_model = (
            overrides.pop("embedding_model", None)
            or os.environ.get("QWEN_EMBEDDING_MODEL")
            or os.environ.get("OPENAI_EMBEDDING_MODEL")
            or "text-embedding-v4"
        )
        return cls(
            api_key=api_key,
            base_url=base_url,
            llm_model=llm_model,
            embedding_model=embedding_model,
            **overrides,
        )
