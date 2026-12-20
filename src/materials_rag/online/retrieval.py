from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9.+-]*")
_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "into", "using", "used", "based", "data", "dataset", "datasets", "database",
    "databases", "model", "models", "learning", "machine", "prediction", "predict",
    "predicting", "materials", "material", "properties", "property", "study", "paper",
}


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if len(t) >= 2 and t not in _STOPWORDS]


def norm_name(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(
        r"\b(the|dataset|datasets|database|databases|db|repository|project|archive|collection|benchmark|library)\b",
        " ",
        s,
    )
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def extract_acronyms(s: str) -> List[str]:
    return [m.lower() for m in re.findall(r"\(([A-Za-z0-9][A-Za-z0-9._-]{1,20})\)", s or "")]


def clean_paper_title(paper_id: str) -> str:
    return re.sub(r"^\d+_", "", paper_id or "").strip()


class SimpleBM25:
    def __init__(self, docs: List[List[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n = len(docs)
        self.doc_lens = [len(d) for d in docs]
        self.avgdl = sum(self.doc_lens) / max(1, self.n)
        self.tfs = [Counter(d) for d in docs]
        df: Counter = Counter()
        for tf in self.tfs:
            for tok in tf:
                df[tok] += 1
        self.idf = {tok: math.log(1.0 + (self.n - c + 0.5) / (c + 0.5)) for tok, c in df.items()}

    def score_all(self, query_tokens: List[str]) -> np.ndarray:
        scores = np.zeros(self.n, dtype=np.float32)
        q_set = Counter(query_tokens)
        for tok, qf in q_set.items():
            idf = self.idf.get(tok)
            if idf is None:
                continue
            for i, tf_map in enumerate(self.tfs):
                tf = tf_map.get(tok, 0)
                if tf <= 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * (self.doc_lens[i] / max(1.0, self.avgdl)))
                scores[i] += qf * idf * (tf * (self.k1 + 1.0)) / denom
        return scores


class Grounder:
    """Deterministic multi-tier canonical entity grounder for draft verification."""

    def __init__(self, active_datasets: List[Dict[str, Any]], ds_by_id: Dict[str, Dict[str, Any]]) -> None:
        self.ds_by_id = ds_by_id
        self.exact_idx: Dict[str, List[str]] = {}
        self.norm_idx: Dict[str, List[str]] = {}
        self.compact_idx: Dict[str, List[str]] = {}
        self.acro_idx: Dict[str, List[str]] = {}

        for r in active_datasets:
            eid = r["entity_id"]
            cands = [r["canonical_title"]] + list(r.get("aliases") or [])
            for c in cands:
                cl = (c or "").strip().lower()
                if cl:
                    self.exact_idx.setdefault(cl, []).append(eid)
                cn = norm_name(c)
                if cn and len(cn) >= 2:
                    self.norm_idx.setdefault(cn, []).append(eid)
                    comp = cn.replace(" ", "")
                    if len(comp) >= 3:
                        self.compact_idx.setdefault(comp, []).append(eid)
                for ac in extract_acronyms(c):
                    if len(ac) >= 2:
                        self.acro_idx.setdefault(ac, []).append(eid)
                        ac_comp = re.sub(r"[^a-z0-9]+", "", ac)
                        if len(ac_comp) >= 3:
                            self.compact_idx.setdefault(ac_comp, []).append(eid)

    def _pick_best(self, eids: List[str]) -> str:
        return sorted(
            set(eids),
            key=lambda e: (
                0 if "base" in (self.ds_by_id[e].get("granularity_tags") or []) else 1,
                -int(self.ds_by_id[e].get("doc_count", 0)),
            ),
        )[0]

    def ground(self, name: str) -> Tuple[Optional[str], str]:
        nl = (name or "").strip().lower()
        if not nl:
            return None, "none"
        if nl in self.exact_idx:
            return self._pick_best(self.exact_idx[nl]), "exact"
        nn = norm_name(name)
        if nn and nn in self.norm_idx:
            return self._pick_best(self.norm_idx[nn]), "norm"
        main_part = re.sub(r"\([^)]*\)", "", name).strip()
        mn = norm_name(main_part)
        if mn and mn in self.norm_idx:
            return self._pick_best(self.norm_idx[mn]), "main_norm"
        for ac in extract_acronyms(name):
            if ac in self.exact_idx:
                return self._pick_best(self.exact_idx[ac]), "acro_exact"
            if ac in self.acro_idx:
                return self._pick_best(self.acro_idx[ac]), "acro"
            ac_comp = re.sub(r"[^a-z0-9]+", "", ac)
            if ac_comp in self.compact_idx:
                return self._pick_best(self.compact_idx[ac_comp]), "acro_compact"
        if nl in self.acro_idx:
            return self._pick_best(self.acro_idx[nl]), "acro_direct"
        comp = nn.replace(" ", "")
        if len(comp) >= 4 and comp in self.compact_idx:
            return self._pick_best(self.compact_idx[comp]), "compact"
        if comp.endswith("lib") and comp[:-3] in self.compact_idx:
            return self._pick_best(self.compact_idx[comp[:-3]]), "lib_strip"
        if comp.endswith("db") and len(comp) >= 6 and comp[:-2] in self.compact_idx:
            return self._pick_best(self.compact_idx[comp[:-2]]), "db_strip"
        return None, "none"


class PrecedentKnowledgeBase:
    """
    In-memory index for DVA v2:
      - Ontological 3-tier denoised partitioning (COMMUNITY_REUSED / PUBLIC_BASE_BENCHMARK / Tier-3 filtered)
      - Paper-level hybrid retrieval (BM25 + max task cosine RRF -> Top-M Precedent Papers)
      - Local peer consensus voting + 2-hop lineage rollup (ZERO static global hubs!)
      - Non-destructive draft hallucination audit
    """

    def __init__(self, kb_dir: Path) -> None:
        self.kb_dir = Path(kb_dir)
        self.datasets = json.loads((self.kb_dir / "datasets.json").read_text(encoding="utf-8"))
        self.relations = json.loads((self.kb_dir / "dataset_relations.json").read_text(encoding="utf-8"))
        self.mentions = json.loads((self.kb_dir / "dataset_mentions.json").read_text(encoding="utf-8"))
        self.ds_ids_all = json.loads((self.kb_dir / "ds_ids.json").read_text(encoding="utf-8"))
        self.ds_vecs = np.load(self.kb_dir / "ds_vecs.npy")
        self.task_vecs = np.load(self.kb_dir / "task_vecs.npy")

        self.ds_by_id: Dict[str, Dict[str, Any]] = {r["entity_id"]: r for r in self.datasets}
        self.ds_idx_by_id: Dict[str, int] = {eid: i for i, eid in enumerate(self.ds_ids_all)}
        self.active_datasets = [
            r for r in self.datasets if not r.get("is_family_anchor") and int(r.get("mention_count", 0)) > 0
        ]
        self.active_ids = [r["entity_id"] for r in self.active_datasets]
        self.active_set = set(self.active_ids)

        self.mentions_by_ds: Dict[str, List[int]] = {}
        self.roles_by_ds: Dict[str, Counter] = {}
        self.mentions_by_paper: Dict[str, List[int]] = {}
        for idx, m in enumerate(self.mentions):
            eid = m["entity_id"]
            pid = m["paper_id"]
            self.mentions_by_ds.setdefault(eid, []).append(idx)
            self.roles_by_ds.setdefault(eid, Counter())[m.get("usage_role", "")] += 1
            self.mentions_by_paper.setdefault(pid, []).append(idx)

        # Pure ontological 3-tier partition (ZERO hardcoded hub lists)
        self.tier1_reused: Set[str] = {
            r["entity_id"] for r in self.active_datasets if int(r.get("doc_count", 0)) >= 2
        }
        self.tier2_public_base: Set[str] = {
            r["entity_id"]
            for r in self.active_datasets
            if int(r.get("doc_count", 0)) == 1
            and set(r.get("granularity_tags") or []) == {"base"}
            and "new_curated" not in self.roles_by_ds.get(r["entity_id"], {})
        }
        self.clean_eligible: Set[str] = self.tier1_reused | self.tier2_public_base

        self.parents_by_ds: Dict[str, List[Tuple[str, str]]] = {}
        self.children_by_ds: Dict[str, List[str]] = {}
        for rel in self.relations:
            s, d, rt = rel["src_id"], rel["dst_id"], rel["relation"]
            if s in self.active_set and d in self.active_set:
                self.parents_by_ds.setdefault(s, []).append((rt, d))
                self.children_by_ds.setdefault(d, []).append(s)

        # Paper-level BM25
        self.paper_ids = sorted(self.mentions_by_paper.keys())
        paper_bm25_docs: List[List[str]] = []
        for pid in self.paper_ids:
            parts = [clean_paper_title(pid), clean_paper_title(pid)]
            for mi in self.mentions_by_paper[pid]:
                m = self.mentions[mi]
                parts.append(m.get("task_description") or "")
                parts.extend(m.get("keywords") or [])
            paper_bm25_docs.append(tokenize(" ".join(parts)))
        self.paper_bm25 = SimpleBM25(paper_bm25_docs)

        # Clean-entity BM25 (only over Tier 1 + Tier 2)
        self.clean_ids = sorted(self.clean_eligible)
        clean_bm25_docs: List[List[str]] = []
        for eid in self.clean_ids:
            r = self.ds_by_id[eid]
            m_idxs = self.mentions_by_ds.get(eid, [])[:6]
            kws = [kw for mi in m_idxs for kw in (self.mentions[mi].get("keywords") or [])]
            tasks = [(self.mentions[mi].get("task_description") or "") for mi in m_idxs]
            blob = " ".join([
                r["canonical_title"],
                r["canonical_title"],
                r["family"],
                " ".join(r.get("aliases") or []),
                r.get("canonical_description") or "",
                " ".join(kws),
                " ".join(tasks),
            ])
            clean_bm25_docs.append(tokenize(blob))
        self.clean_bm25 = SimpleBM25(clean_bm25_docs)

        # Grounder covers all active entities so draft verification is complete
        self.grounder = Grounder(self.active_datasets, self.ds_by_id)

    @property
    def stats(self) -> Dict[str, int]:
        return {
            "papers": len(self.paper_ids),
            "active_datasets": len(self.active_ids),
            "tier1_community_reused": len(self.tier1_reused),
            "tier2_public_base": len(self.tier2_public_base),
            "tier3_filtered_private": len(self.active_ids) - len(self.clean_eligible),
            "lineage_relations": len(self.relations),
            "mentions": len(self.mentions),
        }

    def resolve_clean_ancestors(self, eid: str) -> List[str]:
        out: List[str] = []
        seen: Set[str] = {eid}
        frontier = [eid]
        for _ in range(2):
            nxt = []
            for cur in frontier:
                for _rt, pid in self.parents_by_ds.get(cur, []):
                    if pid not in seen:
                        seen.add(pid)
                        if pid in self.clean_eligible:
                            out.append(pid)
                        nxt.append(pid)
            frontier = nxt
        return out

    def build_evidence_package(
        self,
        query: str,
        query_vec: np.ndarray,
        draft: List[str],
        precedent_papers: int = 15,
        show_papers: int = 5,
        max_reused_cards: int = 8,
        max_tier2_cards: int = 2,
        tier2_min_sim: float = 0.62,
        lineage_rollup_weight: float = 0.7,
    ) -> Dict[str, Any]:
        q_toks = tokenize(query)

        # 2a. Paper-level hybrid RRF retrieval
        pb_scores = self.paper_bm25.score_all(q_toks)
        pb_order = np.argsort(-pb_scores)
        pb_rank = {self.paper_ids[int(pos)]: rk for rk, pos in enumerate(pb_order, start=1) if pb_scores[int(pos)] > 0}

        task_sims = self.task_vecs @ query_vec
        ds_sims = self.ds_vecs @ query_vec

        pd_scores = {pid: float(np.max(task_sims[self.mentions_by_paper[pid]])) for pid in self.paper_ids}
        pd_order = sorted(self.paper_ids, key=lambda p: -pd_scores[p])
        pd_rank = {pid: rk for rk, pid in enumerate(pd_order, start=1)}

        p_rrf = {
            pid: (1.0 / (60.0 + pb_rank[pid]) if pid in pb_rank else 0.0) + (1.0 / (60.0 + pd_rank[pid]))
            for pid in self.paper_ids
        }
        top_papers = sorted(self.paper_ids, key=lambda p: -p_rrf[p])[:precedent_papers]

        # Clean-entity direct relevance (over Tier 1 + Tier 2 only)
        cb_scores = self.clean_bm25.score_all(q_toks)
        cb_order = np.argsort(-cb_scores)
        cb_rank = {self.clean_ids[int(pos)]: rk for rk, pos in enumerate(cb_order, start=1) if cb_scores[int(pos)] > 0}
        cd_scores: Dict[str, float] = {}
        for eid in self.clean_ids:
            ds_s = float(ds_sims[self.ds_idx_by_id[eid]])
            m_idxs = self.mentions_by_ds.get(eid, [])
            t_s = float(np.max(task_sims[m_idxs])) if m_idxs else 0.0
            cd_scores[eid] = max(ds_s, t_s)
        cd_order = sorted(self.clean_ids, key=lambda e: -cd_scores[e])
        cd_rank = {e: rk for rk, e in enumerate(cd_order, start=1)}
        c_rrf = {
            e: (1.0 / (60.0 + cb_rank[e]) if e in cb_rank else 0.0) + (1.0 / (60.0 + cd_rank[e]))
            for e in self.clean_ids
        }

        # 2b. Local Precedent Consensus Voting + Lineage Rollup (ZERO static global hubs)
        vote: Dict[str, float] = Counter()
        direct_papers_cnt: Dict[str, int] = Counter()
        lineage_papers_cnt: Dict[str, int] = Counter()

        for rk, pid in enumerate(top_papers, start=1):
            w_p = (1.0 / math.log2(rk + 1.0)) * max(0.1, pd_scores[pid])
            used_eids = {
                self.mentions[mi]["entity_id"]
                for mi in self.mentions_by_paper[pid]
                if self.mentions[mi]["entity_id"] in self.active_set
            }
            direct_clean = {e for e in used_eids if e in self.clean_eligible}
            for eid in direct_clean:
                vote[eid] += w_p
                direct_papers_cnt[eid] += 1
            rolled: Set[str] = set()
            for eid in used_eids:
                for anc in self.resolve_clean_ancestors(eid):
                    if anc not in direct_clean and anc not in rolled:
                        rolled.add(anc)
                        vote[anc] += lineage_rollup_weight * w_p
                        lineage_papers_cnt[anc] += 1

        top_clean_direct = sorted(self.clean_ids, key=lambda e: -c_rrf[e])[:8]
        for rk, eid in enumerate(top_clean_direct, start=1):
            vote[eid] += 0.35 / math.log2(rk + 1.0)

        t1_ranked = sorted(
            [e for e in vote if e in self.tier1_reused],
            key=lambda e: (-vote[e], -int(self.ds_by_id[e].get("doc_count", 0))),
        )[:max_reused_cards]

        t2_ranked = sorted(
            [
                e
                for e in vote
                if e in self.tier2_public_base
                and (cd_scores.get(e, 0.0) >= tier2_min_sim or (direct_papers_cnt.get(e, 0) >= 1 and cd_rank.get(e, 999) <= 5))
            ],
            key=lambda e: (-cd_scores.get(e, 0.0), -vote[e]),
        )[:max_tier2_cards]

        top_lit_ids = sorted(t1_ranked + t2_ranked, key=lambda e: -vote[e])

        # 2c. Non-destructive Draft Audit
        draft_audit = []
        draft_grounded_ids: Set[str] = set()
        for idx, dname in enumerate(draft, start=1):
            eid, how = self.grounder.ground(dname)
            if eid:
                draft_grounded_ids.add(eid)
                r = self.ds_by_id[eid]
                draft_audit.append({
                    "rank": idx,
                    "draft_name": dname,
                    "status": "VERIFIED",
                    "entity_id": eid,
                    "canonical_title": r["canonical_title"],
                    "corpus_papers": int(r.get("doc_count", 0)),
                    "granularity": ",".join(r.get("granularity_tags") or ["base"]),
                    "direct_precedents": direct_papers_cnt.get(eid, 0),
                    "lineage_precedents": lineage_papers_cnt.get(eid, 0),
                    "match_type": how,
                })
            else:
                draft_audit.append({
                    "rank": idx,
                    "draft_name": dname,
                    "status": "UNVERIFIED",
                    "entity_id": None,
                })

        precedent_paper_summaries = []
        for pid in top_papers:
            bundle = []
            seen_b: Set[str] = set()
            for mi in self.mentions_by_paper[pid]:
                eid = self.mentions[mi]["entity_id"]
                if eid in self.clean_eligible and eid not in seen_b:
                    seen_b.add(eid)
                    bundle.append(self.ds_by_id[eid]["canonical_title"])
                elif eid in self.active_set:
                    for anc in self.resolve_clean_ancestors(eid):
                        if anc not in seen_b:
                            seen_b.add(anc)
                            bundle.append(f"{self.ds_by_id[anc]['canonical_title']} (via child)")
            if bundle:
                precedent_paper_summaries.append({
                    "rank": len(precedent_paper_summaries) + 1,
                    "paper_title": clean_paper_title(pid)[:130],
                    "dense_sim": round(pd_scores[pid], 3),
                    "datasets": bundle,
                })
            if len(precedent_paper_summaries) >= show_papers:
                break

        evidence_cards = []
        for rk, eid in enumerate(top_lit_ids, start=1):
            r = self.ds_by_id[eid]
            m_idxs = self.mentions_by_ds.get(eid, [])
            best_task = ""
            if m_idxs:
                best_mi = m_idxs[int(np.argmax(task_sims[m_idxs]))]
                best_task = f"[{self.mentions[best_mi].get('usage_role', '')}] {(self.mentions[best_mi].get('task_description') or '')[:165]}"
            p_str = ", ".join(
                f"{rt}->{self.ds_by_id[pid]['canonical_title']}" for rt, pid in self.parents_by_ds.get(eid, [])[:2]
            ) or "none"
            evidence_cards.append({
                "rank": rk,
                "entity_id": eid,
                "canonical_title": r["canonical_title"],
                "family": r["family"],
                "tier_label": "COMMUNITY_REUSED" if eid in self.tier1_reused else "PUBLIC_BASE_BENCHMARK",
                "granularity": ",".join(r.get("granularity_tags") or ["base"]),
                "corpus_papers": int(r.get("doc_count", 0)),
                "direct_precedents": direct_papers_cnt.get(eid, 0),
                "lineage_precedents": lineage_papers_cnt.get(eid, 0),
                "in_draft": eid in draft_grounded_ids,
                "parents": p_str,
                "children_count": len(self.children_by_ds.get(eid, [])),
                "desc": re.sub(r"\s+", " ", (r.get("canonical_description") or "")).strip()[:165],
                "best_task": best_task,
            })

        return {
            "draft_audit": draft_audit,
            "precedent_papers": precedent_paper_summaries,
            "evidence_cards": evidence_cards,
        }
