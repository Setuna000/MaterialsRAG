"""Minimal Python API example for MaterialsRAG (DVA v2)."""
from __future__ import annotations

from pathlib import Path

from materials_rag import MaterialsRAGConfig, MaterialsRAGEngine


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config = MaterialsRAGConfig.from_env(repo_root / ".env")
    engine = MaterialsRAGEngine(kb_dir=repo_root / "kb" / "train449", config=config)

    print("KB Stats:", engine.kb.stats)

    task = (
        "We are training a universal machine-learning interatomic potential (MLIP) "
        "for inorganic crystals and solid-state electrolytes, requiring relaxed crystal "
        "structures, DFT relaxation trajectories, atomic forces, stresses, and convex-hull stability benchmarks."
    )
    result = engine.recommend(task, top_k=10)

    print("\nTop-10 Recommended Datasets:")
    for rank, name in enumerate(result["datasets"], start=1):
        print(f"  {rank:2d}. {name}")

    print("\nTop Precedent Papers:")
    for p in result["precedent_papers"]:
        print(f"  [P{p['rank']}] {p['paper_title']} -> {', '.join(p['datasets'])}")


if __name__ == "__main__":
    main()
