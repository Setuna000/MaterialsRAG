from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI

from ..config import MaterialsRAGConfig
from .extractor import SingleTurnExtractor
from .preprocess import preprocess_pdf
from .registry import DashScopeEmbedder, HierarchicalDatasetRegistry, norm_compact, norm_title


def write_csv(path: Path, rows: List[Dict[str, Any]], cols: List[str]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            out = {}
            for c in cols:
                v = r.get(c)
                out[c] = " | ".join(map(str, v)) if isinstance(v, list) else v
            w.writerow(out)


def sort_paper_datasets_for_ingestion(datasets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Order datasets within a paper so upstream/base sources are ingested before derived children."""
    if len(datasets) <= 1:
        return datasets

    all_source_hints = set()
    for d in datasets:
        for sh in d.get("source_hints") or []:
            nt, nc = norm_title(sh), norm_compact(sh)
            if nt:
                all_source_hints.add(nt)
            if nc:
                all_source_hints.add(nc)

    def sort_key(idx_ds: tuple[int, Dict[str, Any]]) -> tuple[int, int, int]:
        idx, d = idx_ds
        names = {
            norm_title(d.get("raw_title", "")),
            norm_title(d.get("official_name_guess", "")),
            norm_compact(d.get("raw_title", "")),
            norm_compact(d.get("official_name_guess", "")),
        }
        names.discard("")
        is_referenced_source = 0 if (names & all_source_hints) else 1
        tags = set(d.get("granularity_tags") or [])
        role = d.get("usage_role", "")
        if role == "new_curated" or "derived" in tags:
            tier = 3
        elif tags & {"subset", "version", "snapshot"}:
            tier = 2
        else:
            tier = 1
        return (is_referenced_source, tier, idx)

    return [d for _, d in sorted(enumerate(datasets), key=sort_key)]


def audit_task_leakage(registry: HierarchicalDatasetRegistry) -> List[Dict[str, str]]:
    """Detect dataset-name / acronym leakage inside task_description."""
    terms = set()
    for r in registry.rows:
        for cand in [r["canonical_title"], r["family"]] + list(r.get("aliases") or []):
            s = str(cand or "").strip()
            if len(s) >= 3 and s.lower() not in ("data", "dataset", "database", "benchmark"):
                terms.add(s)
    sorted_terms = sorted(terms, key=len, reverse=True)
    leaks = []
    for m in registry.mentions:
        td = m["task_description"]
        hit_terms = [
            t
            for t in sorted_terms
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(t)}(?![A-Za-z0-9])", td, re.IGNORECASE)
        ]
        if hit_terms:
            leaks.append(
                {
                    "mention_id": m["mention_id"],
                    "canonical_title": m["canonical_title"],
                    "leaked_terms": ", ".join(hit_terms[:4]),
                    "task_description": td,
                }
            )
    return leaks


def flush_outputs(
    out_dir: Path,
    registry: HierarchicalDatasetRegistry,
    failures: List[Dict[str, str]],
) -> None:
    (out_dir / "datasets.json").write_text(
        json.dumps(registry.rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_csv(
        out_dir / "datasets.csv",
        registry.rows,
        [
            "entity_id",
            "canonical_title",
            "family",
            "granularity_tags",
            "is_family_anchor",
            "version",
            "subset",
            "aliases",
            "doc_count",
            "mention_count",
            "is_seed",
            "canonical_description",
            "disambiguation_note",
        ],
    )
    (out_dir / "dataset_relations.json").write_text(
        json.dumps(registry.relations, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_csv(
        out_dir / "dataset_relations.csv",
        registry.relations,
        ["src_id", "src_title", "relation", "dst_id", "dst_title", "evidence_note"],
    )
    (out_dir / "dataset_mentions.json").write_text(
        json.dumps(registry.mentions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_csv(
        out_dir / "dataset_mentions.csv",
        registry.mentions,
        [
            "mention_id",
            "paper_id",
            "entity_id",
            "canonical_title",
            "family",
            "raw_title",
            "usage_role",
            "task_description",
            "keywords",
            "evidence_quote",
        ],
    )
    with open(out_dir / "resolution_audit.jsonl", "w", encoding="utf-8") as f:
        for row in registry.audit_log:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out_dir / "failed_papers.json").write_text(
        json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def extract_corpus(
    pdf_dir: Path,
    out_dir: Path,
    config: MaterialsRAGConfig,
    seed_file: Optional[Path] = None,
    resume_state_dir: Optional[Path] = None,
    workers: int = 8,
    flush_every: int = 25,
    sim_threshold: float = 0.62,
    top_k: int = 6,
) -> Dict[str, Any]:
    """
    Run the 2-stage offline streaming hierarchical extraction pipeline over a folder of PDFs:
      Step 0: NFKC ligature fix + smart Reference trimming (preserving Data Availability / Methods)
      Step 1: High-concurrency single-turn LLM structured extraction (cached by SHA-256)
      Step 2: Seed-initialized 3-tier incremental entity resolution + typed lineage linking
      Step 2.5: Post-pass canonical title refresh & unlinked high-similarity split audit
    """
    t_all = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir}")

    print(f"[MaterialsRAG Offline] Found {len(pdfs)} PDFs in {pdf_dir}", flush=True)
    failures: List[Dict[str, str]] = []

    # Step 0: Preprocess PDFs
    t0 = time.perf_counter()
    paper_metas = []
    for idx, p in enumerate(pdfs, start=1):
        try:
            paper_metas.append(preprocess_pdf(p, out_dir / "preprocessed"))
        except Exception as exc:
            failures.append({"paper_id": p.stem, "stage": "step0_preprocess", "error": str(exc)})
            print(f"[Step 0] FAILED {p.name}: {exc}", flush=True)
        if idx % 50 == 0 or idx == len(pdfs):
            print(f"[Step 0] Preprocessed {idx}/{len(pdfs)} PDFs (ok={len(paper_metas)}, fail={len(failures)})", flush=True)
    elapsed_step0 = time.perf_counter() - t0

    # Step 1: High-concurrency structured extraction
    t1 = time.perf_counter()
    extractor = SingleTurnExtractor(
        api_key=config.api_key,
        base_url=config.base_url,
        model=config.llm_model,
        temperature=config.temperature,
        max_retries=4,
    )
    extractions, step1_fails = extractor.extract_batch(
        paper_metas,
        out_dir=out_dir / "raw_extractions",
        workers=workers,
        allow_failures=True,
    )
    failures.extend(step1_fails)
    elapsed_step1 = time.perf_counter() - t1

    # Step 2: Streaming hierarchical canonical registry
    t2 = time.perf_counter()
    llm_client = OpenAI(api_key=config.api_key, base_url=config.base_url, timeout=config.timeout)
    embedder = DashScopeEmbedder(
        api_key=config.api_key,
        base_url=config.base_url,
        model=config.embedding_model,
    )
    registry = HierarchicalDatasetRegistry(
        llm_client=llm_client,
        embedder=embedder,
        llm_model=config.llm_model,
        sim_threshold=sim_threshold,
        top_k=top_k,
    )
    if resume_state_dir is not None and (resume_state_dir / "datasets.json").is_file():
        registry.load_existing_state(resume_state_dir)
        print(f"[Step 2] Resumed existing registry from {resume_state_dir} ({len(registry.rows)} rows)", flush=True)
    elif seed_file is not None and seed_file.is_file():
        registry.load_seeds(seed_file)
        print(f"[Step 2] Initialized registry with {len(registry.rows)} seeds from {seed_file}", flush=True)

    for p_idx, e in enumerate(extractions, start=1):
        pid = e["paper_id"]
        for ds in sort_paper_datasets_for_ingestion(e["datasets"]):
            try:
                registry.ingest_item(pid, ds)
            except Exception as exc:
                failures.append(
                    {"paper_id": pid, "stage": f"step2_ingest:{ds.get('raw_title', '')}", "error": str(exc)}
                )
        if p_idx % flush_every == 0 or p_idx == len(extractions):
            flush_outputs(out_dir, registry, failures)
            st = registry.stats
            print(
                f"[Step 2 {p_idx:3d}/{len(extractions)}] mentions={st['total_mentions']} "
                f"| L0={st['l0_exact_hits']} L1_skip={st['l1_skip_new']} L2={st['l2_llm_calls']} "
                f"| rows={len(registry.rows)} rels={len(registry.relations)}",
                flush=True,
            )
    elapsed_step2 = time.perf_counter() - t2

    # Step 2.5: Post-pass audit
    suspected_splits = registry.post_pass_audit(split_sim_threshold=0.85)
    flush_outputs(out_dir, registry, failures)
    leaks = audit_task_leakage(registry)

    summary = {
        "total_pdfs": len(pdfs),
        "extracted_papers": len(extractions),
        "failures": len(failures),
        "datasets": len(registry.rows),
        "relations": len(registry.relations),
        "mentions": len(registry.mentions),
        "suspected_splits": len(suspected_splits),
        "task_name_leaks": len(leaks),
        "registry_stats": registry.stats,
        "embedding_tokens": embedder.total_tokens,
        "elapsed_sec": {
            "step0_preprocess": round(elapsed_step0, 2),
            "step1_extract": round(elapsed_step1, 2),
            "step2_resolve": round(elapsed_step2, 2),
            "total": round(time.perf_counter() - t_all, 2),
        },
    }
    (out_dir / "extraction_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[MaterialsRAG Offline Done] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary
