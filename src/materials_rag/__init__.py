"""
MaterialsRAG: Hierarchical Canonical Literature Knowledge Graph &
Precedent-Grounded Scientific Dataset Recommendation (DVA v2).
"""
from __future__ import annotations

from .config import MaterialsRAGConfig, load_dotenv
from .online.engine import MaterialsRAGEngine

__all__ = ["MaterialsRAGConfig", "MaterialsRAGEngine", "load_dotenv"]
__version__ = "1.0.0"
