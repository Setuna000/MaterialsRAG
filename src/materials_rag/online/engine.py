from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from openai import OpenAI

from ..config import MaterialsRAGConfig
from ..kb.builder import embed_texts
from .retrieval import PrecedentKnowledgeBase

DRAFT_SYSTEM_PROMPT = """You are an expert scientific research assistant specializing in dataset recommendation for materials science, chemistry, and condensed-matter physics.

Given a user's research task description, recommend exactly 10 real, existing public datasets ranked from most relevant (#1) to least relevant (#10).

Guidelines:
- Recommend real, established scientific datasets/databases (do not invent fictional names).
- Match the appropriate granularity to the task: recommend general base repositories when the task needs broad data, or specific widely known subsets/versions/benchmarks when the task explicitly targets a specialized sub-problem.
- Use standard, concise dataset names without extra commentary or numbering inside the name string.
- Return ONLY valid JSON in the exact format:
{"datasets": ["Dataset 1", "Dataset 2", ..., "Dataset 10"]}
"""

REFINE_V2_SYSTEM_PROMPT = """You are a rigorous scientific dataset recommendation editor who performs CONSERVATIVE, EVIDENCE-GUIDED REFINEMENT of an initial closed-book LLM draft using verified literature precedent evidence from a canonical materials-science Knowledge Graph.

You are given:
1. The USER RESEARCH TASK.
2. An INITIAL DRAFT (10 dataset names), audited against the literature Knowledge Graph:
   - `VERIFIED`: confirmed to exist in the literature corpus (showing canonical name, `corpus_papers`, and positive precedent corroboration if present among the most similar precedent papers).
   - `UNVERIFIED`: not found in this literature corpus sample (may be a hallucinated/misremembered name, a generic umbrella portal, or occasionally a real external database absent from this corpus slice).
3. TOP-5 MOST SIMILAR PRECEDENT PAPERS and the clean reusable datasets they co-used.
4. TOP-10 CLEAN PRECEDENT LITERATURE DATASETS (already filtered to exclude single-paper private/derived splits):
   - `COMMUNITY_REUSED` (`corpus_papers >= 2`): independently reused across multiple papers.
   - `PUBLIC_BASE_BENCHMARK` (`corpus_papers = 1`, external `base` repository): specialized single-mention public repository.

Conservative Refinement Principles (CRITICAL):
1. PRESERVE THE VERIFIED BACKBONE (DO NOT OVER-EDIT):
   - Treat the Initial Draft as your starting backbone. NEVER delete a `VERIFIED`, well-established domain repository in the draft (especially #1-#5) merely because it has few or zero matches in the precedent-paper slice—absence from Top-15 similar papers is NOT negative evidence!
   - Do NOT let a `PUBLIC_BASE_BENCHMARK (corpus_papers=1)` displace a `VERIFIED` top-ranked relevant repository (#1-#2) UNLESS the draft's top slot is `UNVERIFIED`/wrong or the single-mention public benchmark directly and uniquely targets the user's exact specialized problem.
2. REPLACE UNVERIFIED HALLUCINATIONS & GENERIC PORTALS:
   - Target `UNVERIFIED` draft items first! Generic umbrella portals (e.g., Materials Data Facility, Springer Materials, NIST Materials Data Repository, Citrine Platform, NOMAD Encyclopedia, TCOD) and plausible-sounding unverified/invented sub-database names should be REPLACED by concrete, task-relevant datasets from the Precedent Literature Evidence.
   - Only keep an `UNVERIFIED` draft item if you are highly confident it is a real, standard, directly essential public database that simply wasn't in this corpus sample.
3. PROMOTE STRONG PRECEDENT CONSENSUS & MODERN BENCHMARKS/SUBSETS:
   - Look closely at `NEW_FROM_LITERATURE` datasets backed by `COMMUNITY_REUSED` status and multiple similar precedent papers (`used_by >= 2/15 similar papers`, or appearing across the Top-5 precedent paper bundles). When they directly fit the task (e.g., modern trajectory/pretraining repositories, specialized domain databases, or co-used child subsets missing from the draft), PROMOTE them into the Top-10 (and into #1-#4 when they directly match the core task!).
   - When the task targets a specialized domain/modality (e.g., MOFs, COFs, polymers, superconductors, catalysis, QA/text, 2D materials, perovskites) and the draft's top items are `UNVERIFIED` or overly generic, promote the verified domain-specific databases supported by similar precedent papers to the top slots (#1-#3).
4. MULTI-GRANULARITY COEXISTENCE:
   - Keep BOTH a foundational base repository and its specialized child subset when similar precedent papers co-use them together and both serve the task.
5. CONCISE STANDARD NAMING (NO DUPLICATES):
   - Return exactly 10 unique dataset names using clean, standard, widely recognized canonical names (keep concise standard names/acronyms as commonly cited in literature—do NOT inflate a clean draft name like "QMOF", "CoRE MOF", "hMOF", "OQMD", "ICSD", "AFLOW", "CSD", "JARVIS-DFT", or "PolyInfo" into a verbose wrapper string).

Return ONLY valid JSON:
{"datasets": ["Dataset 1", "Dataset 2", ..., "Dataset 10"]}
"""


def parse_datasets_json(text: str, top_k: int) -> List[str]:
    t = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if fence:
        t = fence.group(1).strip()
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        t = m.group(0)
    data = json.loads(t)
    raw = data.get("datasets", []) if isinstance(data, dict) else data
    out: List[str] = []
    seen: Set[str] = set()
    for item in raw:
        name = re.sub(r"^\s*\d+[\.\)]\s*", "", str(item or "").strip())
        key = name.lower()
        if name and key not in seen:
            seen.add(key)
            out.append(name)
        if len(out) >= top_k:
            break
    return out


class MaterialsRAGEngine:
    """
    Online Dataset Discovery Engine implementing DVA v2:
      Step 1: Unbiased Closed-Book Draft
      Step 2: Precedent-Paper Consensus + Ontological Lineage Rollup + Non-Destructive Audit (0 LLM)
      Step 3: Conservative Evidence-Guided Refinement (1 LLM call)
    """

    def __init__(self, kb_dir: Path, config: MaterialsRAGConfig) -> None:
        self.config = config
        self.kb = PrecedentKnowledgeBase(kb_dir)
        self.client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout,
        )

    def _call_llm_list(
        self, system_prompt: str, user_msg: str, top_k: int
    ) -> Tuple[List[str], str, Dict[str, int], str]:
        raw_text = ""
        last_err = ""
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        for attempt in range(1, 5):
            try:
                resp = self.client.chat.completions.create(
                    model=self.config.llm_model,
                    temperature=self.config.temperature,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_msg},
                    ],
                )
                u = getattr(resp, "usage", None)
                if u is not None:
                    usage["prompt_tokens"] += int(getattr(u, "prompt_tokens", 0) or 0)
                    usage["completion_tokens"] += int(getattr(u, "completion_tokens", 0) or 0)
                raw_text = resp.choices[0].message.content or ""
                ds_list = parse_datasets_json(raw_text, top_k)
                if ds_list:
                    return ds_list, raw_text, usage, ""
            except Exception as exc:
                last_err = str(exc)
                time.sleep(1.5 * attempt)
        return [], raw_text, usage, last_err

    def _generate_draft(self, query: str, top_k: int) -> Tuple[List[str], Dict[str, int]]:
        user_msg = f"Research Task:\n{query}\n\nReturn exactly {top_k} ranked dataset names as JSON."
        ds_list, _, usage, _ = self._call_llm_list(DRAFT_SYSTEM_PROMPT, user_msg, top_k)
        return ds_list, usage

    def _format_refine_prompt(self, query: str, pkg: Dict[str, Any], top_k: int) -> str:
        n_prec = self.config.precedent_papers
        draft_lines = []
        for a in pkg["draft_audit"]:
            if a["status"] == "VERIFIED":
                prec_parts = []
                if a["direct_precedents"] > 0:
                    prec_parts.append(f"corroborated by {a['direct_precedents']}/{n_prec} similar papers")
                if a["lineage_precedents"] > 0:
                    prec_parts.append(f"+{a['lineage_precedents']} via child subset")
                prec_str = f", {', '.join(prec_parts)}" if prec_parts else ""
                draft_lines.append(
                    f"  [{a['rank']}] {a['draft_name']} -> VERIFIED (canonical=\"{a['canonical_title']}\", "
                    f"gran={a['granularity']}, corpus_papers={a['corpus_papers']}{prec_str})"
                )
            else:
                draft_lines.append(f"  [{a['rank']}] {a['draft_name']} -> UNVERIFIED (not in corpus)")

        paper_lines = [
            f"  [P{p['rank']}] \"{p['paper_title']}\" -> used: {', '.join(p['datasets'])}"
            for p in pkg["precedent_papers"]
        ]

        card_lines = []
        for c in pkg["evidence_cards"]:
            tag = "ALREADY_IN_DRAFT" if c["in_draft"] else "NEW_FROM_LITERATURE"
            prec_parts = []
            if c["direct_precedents"] > 0:
                prec_parts.append(f"used_by={c['direct_precedents']}/{n_prec} similar papers")
            if c["lineage_precedents"] > 0:
                prec_parts.append(f"+{c['lineage_precedents']} via child")
            prec_str = " | " + " ".join(prec_parts) if prec_parts else ""
            card_lines.append(
                f"  [E{c['rank']}] {c['canonical_title']} | {c['tier_label']} | {tag}\n"
                f"       gran={c['granularity']} | corpus_papers={c['corpus_papers']}{prec_str} "
                f"| parents=[{c['parents']}] | children={c['children_count']}\n"
                f"       desc: {c['desc']}\n"
                f"       best_task: {c['best_task']}"
            )

        return (
            f"USER RESEARCH TASK:\n{query}\n\n"
            f"INITIAL DRAFT (WITH LITERATURE VERIFICATION AUDIT):\n" + "\n".join(draft_lines) + "\n\n"
            f"TOP-{len(paper_lines)} MOST SIMILAR PRECEDENT PAPERS (CLEAN CO-USAGE BUNDLES):\n"
            + ("\n".join(paper_lines) if paper_lines else "  (none)")
            + "\n\n"
            f"TOP-{len(card_lines)} CLEAN PRECEDENT LITERATURE DATASETS:\n"
            + ("\n".join(card_lines) if card_lines else "  (none)")
            + f"\n\nApply conservative, evidence-guided refinement and return exactly {top_k} ranked dataset names as JSON ONLY."
        )

    def recommend(
        self,
        query: str,
        top_k: Optional[int] = None,
        draft: Optional[List[str]] = None,
        query_vec: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Recommend ranked datasets for a single research task query."""
        k = top_k or self.config.top_k
        draft_usage = {"prompt_tokens": 0, "completion_tokens": 0}
        if draft is None:
            draft, draft_usage = self._generate_draft(query, k)

        emb_tokens = 0
        if query_vec is None:
            vecs, emb_tokens = embed_texts(self.client, [query], model=self.config.embedding_model, batch_size=1)
            query_vec = vecs[0]

        pkg = self.kb.build_evidence_package(
            query=query,
            query_vec=query_vec,
            draft=draft,
            precedent_papers=self.config.precedent_papers,
            show_papers=self.config.show_papers,
            max_reused_cards=self.config.max_reused_cards,
            max_tier2_cards=self.config.max_tier2_cards,
            tier2_min_sim=self.config.tier2_min_sim,
            lineage_rollup_weight=self.config.lineage_rollup_weight,
        )
        user_msg = self._format_refine_prompt(query, pkg, k)
        final_ds, raw_text, refine_usage, err = self._call_llm_list(REFINE_V2_SYSTEM_PROMPT, user_msg, k)
        if not final_ds:
            final_ds = list(draft[:k])

        return {
            "query": query,
            "datasets": final_ds,
            "draft": draft,
            "verified_in_draft": sum(1 for a in pkg["draft_audit"] if a["status"] == "VERIFIED"),
            "precedent_papers": pkg["precedent_papers"],
            "evidence_cards": pkg["evidence_cards"],
            "draft_audit": pkg["draft_audit"],
            "usage": {
                "query_embed_tokens": emb_tokens,
                "draft_tokens": draft_usage,
                "refine_tokens": refine_usage,
            },
            "raw_refine": raw_text,
            "error": err,
        }

    def recommend_batch(
        self,
        items: List[Dict[str, Any]],
        top_k: Optional[int] = None,
        draft_by_id: Optional[Dict[str, List[str]]] = None,
        workers: int = 6,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Batch recommendation over a list of {'id': ..., 'query': ...} items."""
        k = top_k or self.config.top_k
        t0 = time.perf_counter()
        q_vecs, q_emb_tok = embed_texts(
            self.client,
            [it["query"] for it in items],
            model=self.config.embedding_model,
            batch_size=10,
        )

        lock = threading.Lock()
        agg = {
            "draft_calls": 0,
            "draft_prompt_tokens": 0,
            "draft_completion_tokens": 0,
            "refine_calls": 0,
            "refine_prompt_tokens": 0,
            "refine_completion_tokens": 0,
        }
        out_by_id: Dict[str, Dict[str, Any]] = {}

        def _work(idx: int, it: Dict[str, Any]) -> Dict[str, Any]:
            iid = it["id"]
            pre_draft = draft_by_id.get(iid) if draft_by_id else None
            res = self.recommend(it["query"], top_k=k, draft=pre_draft, query_vec=q_vecs[idx])
            res["id"] = iid
            with lock:
                if pre_draft is None:
                    agg["draft_calls"] += 1
                    agg["draft_prompt_tokens"] += res["usage"]["draft_tokens"]["prompt_tokens"]
                    agg["draft_completion_tokens"] += res["usage"]["draft_tokens"]["completion_tokens"]
                agg["refine_calls"] += 1
                agg["refine_prompt_tokens"] += res["usage"]["refine_tokens"]["prompt_tokens"]
                agg["refine_completion_tokens"] += res["usage"]["refine_tokens"]["completion_tokens"]
            return res

        with ThreadPoolExecutor(max_workers=max(1, workers)) as exe:
            futs = {exe.submit(_work, i, it): it["id"] for i, it in enumerate(items)}
            done = 0
            for fut in as_completed(futs):
                r = fut.result()
                out_by_id[r["id"]] = r
                done += 1
                if done % 25 == 0 or done == len(items):
                    print(f"[MaterialsRAG Batch] {done}/{len(items)} done ({time.perf_counter()-t0:.1f}s)", flush=True)

        ordered = [out_by_id[it["id"]] for it in items]
        summary = {
            "model": self.config.llm_model,
            "embedding_model": self.config.embedding_model,
            "items": len(items),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "query_embed_tokens": q_emb_tok,
            "avg_verified_in_draft": round(sum(r["verified_in_draft"] for r in ordered) / max(1, len(ordered)), 2),
            "avg_evidence_cards": round(sum(len(r["evidence_cards"]) for r in ordered) / max(1, len(ordered)), 2),
            "usage": agg,
        }
        return ordered, summary
