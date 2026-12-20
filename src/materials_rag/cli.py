from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from .config import MaterialsRAGConfig
from .kb.builder import build_hierarchical_kb
from .kb.viewer import export_graph_viewer
from .offline.pipeline import extract_corpus
from .online.engine import MaterialsRAGEngine


def cmd_extract(args: argparse.Namespace) -> int:
    cfg = MaterialsRAGConfig.from_env(args.env_file)
    extract_corpus(
        pdf_dir=args.pdf_dir,
        out_dir=args.out_dir,
        config=cfg,
        seed_file=args.seed_file,
        resume_state_dir=args.resume_from,
        workers=args.workers,
        flush_every=args.flush_every,
    )
    return 0


def cmd_build_kb(args: argparse.Namespace) -> int:
    cfg = MaterialsRAGConfig.from_env(args.env_file)
    excl = [p.strip() for p in (args.exclude_prefixes or "").split(",") if p.strip()]
    build_hierarchical_kb(
        src_dir=args.extract_dir,
        out_dir=args.kb_dir,
        config=cfg,
        exclude_prefixes=excl,
    )
    if args.with_viewer:
        export_graph_viewer(args.kb_dir, args.kb_dir / "graph_viewer.html")
    return 0


def cmd_visualize(args: argparse.Namespace) -> int:
    out_html = args.out_html or (args.kb_dir / "graph_viewer.html")
    export_graph_viewer(args.kb_dir, out_html)
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    cfg = MaterialsRAGConfig.from_env(args.env_file, top_k=args.top_k)
    engine = MaterialsRAGEngine(kb_dir=args.kb_dir, config=cfg)

    if args.batch_file is not None:
        items = json.loads(args.batch_file.read_text(encoding="utf-8"))
        draft_by_id = None
        if args.draft_answers and args.draft_answers.is_file():
            draft_obj = json.loads(args.draft_answers.read_text(encoding="utf-8"))
            draft_by_id = {a["id"]: list(a["datasets"]) for a in draft_obj["answers"]}

        results, summary = engine.recommend_batch(
            items=items,
            top_k=args.top_k,
            draft_by_id=draft_by_id,
            workers=args.workers,
        )
        out_dir = args.out_dir or Path("outputs/batch_run")
        out_dir.mkdir(parents=True, exist_ok=True)
        answers = [{"id": r["id"], "datasets": r["datasets"]} for r in results]
        (out_dir / "answers.json").write_text(
            json.dumps(
                {
                    "system_name": f"MaterialsRAG (DVA v2, {cfg.llm_model})",
                    "system_params": {
                        "kb_dir": str(args.kb_dir),
                        "model": cfg.llm_model,
                        "embedding_model": cfg.embedding_model,
                        "static_hubs": 0,
                        "top_k": args.top_k,
                    },
                    "top_k": args.top_k,
                    "answers": answers,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        with open(out_dir / "trace.jsonl", "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (out_dir / "run_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Batch complete! Saved to {out_dir}\n{json.dumps(summary, ensure_ascii=False)}")
        return 0

    if not args.task:
        print("Error: Provide either a research task string or --batch-file.", file=sys.stderr)
        return 2

    res = engine.recommend(args.task, top_k=args.top_k)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    print("\n=== MaterialsRAG (DVA v2) Recommended Datasets ===")
    for rk, name in enumerate(res["datasets"], start=1):
        print(f"  {rk:2d}. {name}")
    print(f"\n[Draft Audit] Verified in KB: {res['verified_in_draft']}/{len(res['draft'])}")
    print("\n[Top Precedent Papers]")
    for p in res["precedent_papers"]:
        print(f"  [P{p['rank']}] {p['paper_title']} -> {', '.join(p['datasets'])}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="materials-rag",
        description="MaterialsRAG: Hierarchical Literature KG & Precedent-Grounded Dataset Discovery (DVA v2)",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    # 1. extract
    p_ext = sub.add_parser("extract", help="Offline Stage 1-2: Extract datasets & lineage from literature PDFs")
    p_ext.add_argument("--pdf-dir", type=Path, required=True, help="Directory containing PDF papers")
    p_ext.add_argument("--out-dir", type=Path, required=True, help="Output directory for canonical tables")
    p_ext.add_argument("--seed-file", type=Path, default=Path("seeds/seed_datasets.json"), help="Seed registry JSON")
    p_ext.add_argument("--resume-from", type=Path, default=None, help="Optional existing extraction dir to resume")
    p_ext.add_argument("--env-file", type=Path, default=None)
    p_ext.add_argument("--workers", type=int, default=8)
    p_ext.add_argument("--flush-every", type=int, default=25)
    p_ext.set_defaults(func=cmd_extract)

    # 2. build-kb
    p_kb = sub.add_parser("build-kb", help="Offline Stage 3: Build dual-layer vectors and hierarchical KG")
    p_kb.add_argument("--extract-dir", type=Path, required=True, help="Directory with datasets/relations/mentions JSON")
    p_kb.add_argument("--kb-dir", type=Path, required=True, help="Output KB directory")
    p_kb.add_argument("--exclude-prefixes", type=str, default="", help="Comma-separated paper prefixes to exclude")
    p_kb.add_argument("--with-viewer", action="store_true", help="Also generate standalone graph_viewer.html")
    p_kb.add_argument("--env-file", type=Path, default=None)
    p_kb.set_defaults(func=cmd_build_kb)

    # 3. visualize
    p_vis = sub.add_parser("visualize", help="Export zero-dependency interactive HTML5 Canvas KG viewer")
    p_vis.add_argument("--kb-dir", type=Path, default=Path("kb/train449"))
    p_vis.add_argument("--out-html", type=Path, default=None)
    p_vis.set_defaults(func=cmd_visualize)

    # 4. query
    p_q = sub.add_parser("query", help="Online DVA v2: Recommend datasets for a research task or batch JSON")
    p_q.add_argument("task", nargs="?", default=None, help="Research task description")
    p_q.add_argument("--kb-dir", type=Path, default=Path("kb/train449"))
    p_q.add_argument("--batch-file", type=Path, default=None, help="JSON list of {'id', 'query'} items")
    p_q.add_argument("--draft-answers", type=Path, default=None, help="Optional precomputed Step-1 draft answers.json")
    p_q.add_argument("--out-dir", type=Path, default=None, help="Output directory for --batch-file mode")
    p_q.add_argument("--top-k", type=int, default=10)
    p_q.add_argument("--workers", type=int, default=6)
    p_q.add_argument("--json", action="store_true", help="Print full JSON result for single query")
    p_q.add_argument("--env-file", type=Path, default=None)
    p_q.set_defaults(func=cmd_query)

    return ap


def main(argv: Optional[list[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
