from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import faiss
import networkx as nx
import numpy as np
from openai import OpenAI

from ..config import MaterialsRAGConfig


def write_faiss_index_safe(index: faiss.Index, path: Path) -> None:
    """Unicode-path safe FAISS index writer via ASCII temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(suffix=".index", prefix="mrag_")
    os.close(fd)
    try:
        faiss.write_index(index, tmp_name)
        shutil.copy2(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def read_faiss_index_safe(path: Path) -> faiss.Index:
    """Unicode-path safe FAISS index reader via ASCII temp file."""
    fd, tmp_name = tempfile.mkstemp(suffix=".index", prefix="mrag_")
    os.close(fd)
    try:
        shutil.copy2(path, tmp_name)
        return faiss.read_index(tmp_name)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def embed_texts(
    client: OpenAI,
    texts: List[str],
    model: str = "text-embedding-v4",
    batch_size: int = 10,
) -> Tuple[np.ndarray, int]:
    if not texts:
        return np.zeros((0, 1024), dtype=np.float32), 0
    all_vecs: List[List[float]] = []
    total_tokens = 0
    for i in range(0, len(texts), batch_size):
        batch = [(t or "empty").strip()[:4000] or "empty" for t in texts[i : i + batch_size]]
        for attempt in range(1, 5):
            try:
                resp = client.embeddings.create(model=model, input=batch)
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    total_tokens += int(getattr(usage, "total_tokens", 0) or 0)
                for item in resp.data:
                    all_vecs.append(item.embedding)
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * attempt)
    arr = np.asarray(all_vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms, total_tokens


def clean_and_filter_tables(
    datasets: List[Dict[str, Any]],
    relations: List[Dict[str, Any]],
    mentions: List[Dict[str, Any]],
    exclude_prefixes: Optional[List[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Step 2.6 deterministic cleanup + optional leak-free paper exclusion:
      1. Strip bracketed citation artifacts like '[34]' from canonical_title.
      2. Merge exact duplicate snapshot nodes sharing (family, version, subset).
      3. Drop pure pretrained-model weight entries accidentally extracted.
      4. Optionally exclude mentions from `exclude_prefixes` papers.
      5. Recompute doc_count / mention_count and prune orphan non-seed nodes & dangling edges.
    """
    exclude_prefixes = exclude_prefixes or []
    ds_map: Dict[str, Dict[str, Any]] = {r["entity_id"]: dict(r) for r in datasets}

    cleaned_titles = 0
    for r in ds_map.values():
        old_t = r["canonical_title"]
        new_t = re.sub(r"\s*\[\d+\]\s*", " ", old_t).strip()
        if new_t != old_t:
            if r.get("version") and r["version"] not in new_t:
                new_t = f"{new_t} v{r['version']}"
            r["canonical_title"] = new_t
            r["aliases"] = [a for a in (r.get("aliases") or []) if not re.search(r"\[\d+\]", a)]
            if new_t not in r["aliases"]:
                r["aliases"].insert(0, new_t)
            cleaned_titles += 1

    redirect: Dict[str, str] = {}
    snap_seen: Dict[Tuple[str, str, str], str] = {}
    for eid, r in list(ds_map.items()):
        ver = str(r.get("version") or "").strip().lower()
        sub = str(r.get("subset") or "").strip().lower()
        fam = str(r.get("family") or "").strip().lower()
        if ver and not sub and "snapshot" in (r.get("granularity_tags") or []):
            key = (fam, ver, sub)
            if key in snap_seen:
                keep_id = snap_seen[key]
                redirect[eid] = keep_id
                keep = ds_map[keep_id]
                seen_a = {a.lower() for a in keep.get("aliases") or []}
                for a in [r["canonical_title"]] + list(r.get("aliases") or []):
                    if a and a.lower() not in seen_a:
                        keep["aliases"].append(a)
                        seen_a.add(a.lower())
                del ds_map[eid]
            else:
                snap_seen[key] = eid

    dropped_models = []
    for eid, r in list(ds_map.items()):
        if re.fullmatch(r"MACE-MP-0[a-z0-9\-]*", r["canonical_title"], re.IGNORECASE):
            dropped_models.append((eid, r["canonical_title"]))
            del ds_map[eid]

    excl_mentions = 0
    kept_mentions: List[Dict[str, Any]] = []
    for m in mentions:
        pid = m["paper_id"]
        if exclude_prefixes and any(pid.startswith(p) for p in exclude_prefixes):
            excl_mentions += 1
            continue
        eid = redirect.get(m["entity_id"], m["entity_id"])
        if eid not in ds_map:
            continue
        nm = dict(m)
        nm["entity_id"] = eid
        nm["canonical_title"] = ds_map[eid]["canonical_title"]
        nm["family"] = ds_map[eid]["family"]
        kept_mentions.append(nm)

    papers_by_ent: Dict[str, Set[str]] = {eid: set() for eid in ds_map}
    mcount_by_ent: Dict[str, int] = {eid: 0 for eid in ds_map}
    for m in kept_mentions:
        papers_by_ent[m["entity_id"]].add(m["paper_id"])
        mcount_by_ent[m["entity_id"]] += 1

    for eid, r in ds_map.items():
        r["doc_count"] = len(papers_by_ent[eid])
        r["mention_count"] = mcount_by_ent[eid]

    rel_seen: Set[Tuple[str, str, str]] = set()
    temp_rels: List[Dict[str, Any]] = []
    for rel in relations:
        s = redirect.get(rel["src_id"], rel["src_id"])
        d = redirect.get(rel["dst_id"], rel["dst_id"])
        r_type = rel["relation"]
        if s == d or s not in ds_map or d not in ds_map:
            continue
        key = (s, r_type, d)
        if key in rel_seen:
            continue
        rel_seen.add(key)
        temp_rels.append(
            {
                "src_id": s,
                "src_title": ds_map[s]["canonical_title"],
                "relation": r_type,
                "dst_id": d,
                "dst_title": ds_map[d]["canonical_title"],
                "evidence_note": rel.get("evidence_note", ""),
            }
        )

    active_ids = {eid for eid, r in ds_map.items() if r["mention_count"] > 0 or r.get("is_seed")}
    changed = True
    while changed:
        changed = False
        for rel in temp_rels:
            if rel["src_id"] in active_ids and rel["dst_id"] not in active_ids:
                active_ids.add(rel["dst_id"])
                changed = True

    final_ds = sorted((r for eid, r in ds_map.items() if eid in active_ids), key=lambda x: x["entity_id"])
    final_rels = [r for r in temp_rels if r["src_id"] in active_ids and r["dst_id"] in active_ids]

    stats = {
        "cleaned_titles": cleaned_titles,
        "merged_duplicates": redirect,
        "dropped_models": dropped_models,
        "excluded_mentions": excl_mentions,
        "final_datasets": len(final_ds),
        "final_relations": len(final_rels),
        "final_mentions": len(kept_mentions),
        "unique_papers": len({m["paper_id"] for m in kept_mentions}),
    }
    return final_ds, final_rels, kept_mentions, stats


def build_hierarchical_kb(
    src_dir: Path,
    out_dir: Path,
    config: MaterialsRAGConfig,
    exclude_prefixes: Optional[List[str]] = None,
    strong_sim: float = 0.80,
    weak_sim: float = 0.60,
    kw_overlap: float = 0.70,
    max_task_merge: int = 10,
) -> Dict[str, Any]:
    """Build dual-layer vector indexes and directed hierarchical knowledge graph from extraction outputs."""
    t0 = time.perf_counter()
    client = OpenAI(api_key=config.api_key, base_url=config.base_url, timeout=config.timeout)

    raw_ds = json.loads((src_dir / "datasets.json").read_text(encoding="utf-8"))
    raw_rels = json.loads((src_dir / "dataset_relations.json").read_text(encoding="utf-8"))
    raw_mentions = json.loads((src_dir / "dataset_mentions.json").read_text(encoding="utf-8"))

    ds_list, rel_list, mention_list, clean_stats = clean_and_filter_tables(
        raw_ds, raw_rels, raw_mentions, exclude_prefixes=exclude_prefixes
    )
    print(f"[Step 2.6 Cleanup] {json.dumps(clean_stats, ensure_ascii=False)}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "datasets.json").write_text(json.dumps(ds_list, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "dataset_relations.json").write_text(json.dumps(rel_list, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "dataset_mentions.json").write_text(json.dumps(mention_list, ensure_ascii=False, indent=2), encoding="utf-8")

    # 1. Embed tasks and canonical dataset descriptions
    print(f"[Embed] Embedding {len(mention_list)} tasks and {len(ds_list)} datasets...", flush=True)
    task_texts = [m["task_description"] for m in mention_list]
    ds_texts = [
        f"{r['canonical_title']} | aliases: {', '.join((r.get('aliases') or [])[:6])} "
        f"| family: {r['family']} | {r.get('canonical_description', '')}"
        for r in ds_list
    ]
    task_vecs, tok_t = embed_texts(client, task_texts, model=config.embedding_model)
    ds_vecs, tok_d = embed_texts(client, ds_texts, model=config.embedding_model)

    np.save(out_dir / "task_vecs.npy", task_vecs)
    np.save(out_dir / "ds_vecs.npy", ds_vecs)
    (out_dir / "task_ids.json").write_text(
        json.dumps([m["mention_id"] for m in mention_list], ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "ds_ids.json").write_text(
        json.dumps([r["entity_id"] for r in ds_list], ensure_ascii=False), encoding="utf-8"
    )

    dim = task_vecs.shape[1]
    task_index = faiss.IndexFlatIP(dim)
    task_index.add(task_vecs)
    write_faiss_index_safe(task_index, out_dir / "faiss_tasks.index")

    ds_index = faiss.IndexFlatIP(dim)
    ds_index.add(ds_vecs)
    write_faiss_index_safe(ds_index, out_dir / "faiss_datasets.index")

    # 2. Build directed weighted hierarchical heterogeneous graph
    G = nx.DiGraph()
    for r in ds_list:
        G.add_node(
            r["entity_id"],
            node_type="dataset",
            title=r["canonical_title"],
            family=r["family"],
            granularity=",".join(r.get("granularity_tags") or []),
            is_family_anchor=bool(r.get("is_family_anchor", False)),
            doc_count=int(r.get("doc_count", 0)),
        )

    role_weights = {
        "train_eval": 1.0,
        "pretrain": 1.0,
        "benchmark_test": 1.0,
        "new_curated": 1.0,
        "structure_source": 0.75,
    }
    for m in mention_list:
        doc_nid = f"doc::{m['paper_id']}"
        if not G.has_node(doc_nid):
            G.add_node(doc_nid, node_type="document")
        tid = m["mention_id"]
        G.add_node(
            tid,
            node_type="task",
            dataset_id=m["entity_id"],
            usage_role=m.get("usage_role", "train_eval"),
        )
        G.add_edge(doc_nid, tid, edge_type="HAS_TASK", weight=0.6)
        G.add_edge(tid, doc_nid, edge_type="IN_DOC", weight=0.4)
        w_role = role_weights.get(m.get("usage_role", "train_eval"), 1.0)
        G.add_edge(tid, m["entity_id"], edge_type="USES", weight=w_role)
        G.add_edge(m["entity_id"], tid, edge_type="USED_BY", weight=0.5 * w_role)

    sim_mat = task_vecs @ task_vecs.T
    kw_sets = [{w.lower().strip() for w in (m.get("keywords") or []) if w.strip()} for m in mention_list]
    task_edges_added = 0
    for i in range(len(mention_list)):
        row_sims = sim_mat[i]
        cand_idx = np.where(row_sims >= weak_sim)[0]
        cand_idx = cand_idx[np.argsort(-row_sims[cand_idx])]
        added_i = 0
        for j in cand_idx:
            if j == i:
                continue
            s = float(row_sims[j])
            accept = s >= strong_sim
            if not accept:
                kwi, kwj = kw_sets[i], kw_sets[j]
                if kwi and kwj and (len(kwi & kwj) / min(len(kwi), len(kwj))) >= kw_overlap:
                    accept = True
            if accept:
                G.add_edge(
                    mention_list[i]["mention_id"],
                    mention_list[j]["mention_id"],
                    edge_type="SIMILAR_TASK",
                    weight=round(s, 4),
                )
                task_edges_added += 1
                added_i += 1
                if added_i >= max_task_merge:
                    break

    up_weights = {"SNAPSHOT_OF": 0.60, "SUBSET_OF": 0.45, "VERSION_OF": 0.35, "DERIVED_FROM": 0.25}
    hier_edges_added = 0
    for rel in rel_list:
        s, d, rt = rel["src_id"], rel["dst_id"], rel["relation"]
        G.add_edge(s, d, edge_type=rt, weight=up_weights.get(rt, 0.25))
        G.add_edge(d, s, edge_type=f"REV_{rt}", weight=0.10)
        hier_edges_added += 1

    nx.write_graphml(G, out_dir / "hierarchical_kg.graphml")
    meta = {
        **clean_stats,
        "graph_nodes": G.number_of_nodes(),
        "graph_edges": G.number_of_edges(),
        "task_sim_edges": task_edges_added,
        "hierarchy_pairs": hier_edges_added,
        "embedding_tokens": tok_t + tok_d,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "kb_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Build KB Done] {json.dumps(meta, ensure_ascii=False)}", flush=True)
    return meta
