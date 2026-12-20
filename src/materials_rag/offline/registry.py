from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from openai import OpenAI

from .extractor import VALID_GRANULARITY_TAGS, parse_json_object


VALID_RELATIONS = ("SUBSET_OF", "VERSION_OF", "SNAPSHOT_OF", "DERIVED_FROM")
VALID_ACTIONS = (
    "EXACT_SAME",
    "CHILD_OF",
    "PARENT_OF",
    "SIBLING_VERSION",
    "UNRELATED_NEW",
)

RESOLUTION_SYSTEM_PROMPT = """You are a STRICT materials-science dataset entity-resolution and hierarchy-linking judge.
You are maintaining a hierarchical canonical dataset registry at L2 granularity (keeping distinct versions, snapshots, subsets, and derived datasets as SEPARATE rows linked via typed relations).

Given ONE newly extracted dataset mention (INCOMING) and up to 6 candidate existing rows (CANDIDATES), choose EXACTLY ONE action:

1. "EXACT_SAME":
   - Use ONLY when INCOMING refers to the EXACT SAME underlying L2 dataset as one candidate (e.g., naming variation, acronym, full name, or minor formatting difference such as "Alexandria Database" == "Alexandria", "MP database" == "Materials Project", "OC22 dataset" == "Open Catalyst 2022 (OC22)").
   - NEVER choose EXACT_SAME if:
     * candidate has is_family_anchor=true and INCOMING is a specific release/version (e.g., OC20 or OC22 vs Open Catalyst Project (OC)) -> use CHILD_OF instead!
     * version/year/snapshot differs (e.g., OC20 vs OC22; MP-2018.6.1 vs Materials Project; MP v2023.11.1 vs Materials Project; OMat24 vs OMat24-1M).
     * subset/split differs (e.g., MP-20 vs Materials Project; MPtrj vs Materials Project; JARVIS-DFT vs JARVIS; sAlexandria vs Alexandria; OQMD-EXP vs OQMD; matbench_perovskites vs Matbench).
     * one is a derived/combined dataset (e.g., Alex-MP-20, TextEdge, Matbench Discovery, MP-20-Charge).
     * candidate's disambiguation_note explicitly forbids merging them.

2. "CHILD_OF":
   - INCOMING is a specific version, snapshot, subset, split, or derived dataset of ONE OR MORE existing candidates.
   - HARD PROVENANCE RULE (CRITICAL — ZERO HALLUCINATED EDGES):
     * You may ONLY link INCOMING as CHILD_OF a candidate `target_id` if INCOMING's own text (`raw_title`, `official_name_guess`, `source_hints`, `family_hint`, `description`, or `evidence_quote`) EXPLICITLY indicates provenance from that candidate, OR the candidate's `disambiguation_note` explicitly names INCOMING as its child.
     * NEVER guess a parent database solely from similar materials domain or high embedding similarity (e.g., do NOT link a standalone dataset like TB3 to Alexandria or Materials Project unless INCOMING explicitly states it was derived from it!). When provenance is not explicitly stated, choose "UNRELATED_NEW".
   - Create a NEW row for INCOMING and link `parents` to all explicitly evidenced candidate IDs with typed relations:
     * "VERSION_OF": official numbered/year release of a family/anchor (e.g., OC20 -> Open Catalyst Project (OC), OC22 -> Open Catalyst Project (OC), rMD17 -> MD17).
     * "SNAPSHOT_OF": dated/API snapshot of a living database (e.g., Materials Project v2023.11.1 -> Materials Project, MP-2018.6.1 -> Materials Project).
     * "SUBSET_OF": filtered subset or task split of a parent database (e.g., MP-20 -> Materials Project, MPtrj -> Materials Project, JARVIS-DFT -> JARVIS, sAlexandria -> Alexandria, OMat24-1M -> OMat24, matbench_perovskites -> Matbench).
     * "DERIVED_FROM": newly constructed/recomputed/merged dataset built from one or more upstream databases (e.g., Alex-MP-20 -> [Alexandria, Materials Project], TextEdge -> [Materials Project], LeMat-Bulk -> [Materials Project, OQMD, Alexandria]).
   - Multi-parent links are encouraged when truly and explicitly derived from multiple candidates!

3. "PARENT_OF":
   - INCOMING is a broader base/parent database for one or more existing narrower child candidates already in the table (e.g., INCOMING is "Alexandria" base database while "sAlexandria" or "Alex-MP-20" is already in CANDIDATES).
   - Create a NEW row for INCOMING and list existing children in `children_to_backfill`.

4. "SIBLING_VERSION":
   - INCOMING is a distinct sibling release/version/subset in the SAME family as one of the candidates (e.g., OC22 vs OC20 when no base anchor candidate is present), and should NOT be merged into the sibling nor made a child of the sibling.
   - Create a NEW row sharing the same `family`. If a base family anchor IS present in CANDIDATES (like Open Catalyst Project (OC)), prefer "CHILD_OF" pointing to that anchor instead of SIBLING_VERSION.

5. "UNRELATED_NEW":
   - INCOMING is a genuinely distinct dataset unrelated to all candidates. Create a NEW row.

RETURN ONLY VALID JSON WITH "reason" FIRST (think carefully BEFORE committing to action/parents!):
{
  "reason": "First, briefly check whether INCOMING explicitly matches or derives from ANY of the provided CANDIDATES by entity_id. State your conclusion clearly.",
  "action": "EXACT_SAME | CHILD_OF | PARENT_OF | SIBLING_VERSION | UNRELATED_NEW",
  "matched_id": "candidate entity_id or null (ONLY when action == EXACT_SAME, MUST be one of the provided candidate entity_ids)",
  "canonical_title": "CONCISE standard display title actually used in literature (e.g., 'Alex-MP-20', 'Alex-MP-ICSD', 'MP-20', 'MPtrj', 'sAlexandria', 'sAlex25', 'OMat24-1M', 'JARVIS-DFT 3D', 'Matbench Dielectric (matbench_dielectric)', 'Materials Project v2023.11.1', 'Open Catalyst 2022 (OC22)'). NEVER invent long verbose descriptive expansions.",
  "family": "Canonical L1 family name",
  "granularity_tags": ["subset"],
  "version": "normalized version/snapshot string or null",
  "subset": "normalized subset string or null",
  "parents": [
    {"target_id": "MUST be one of the provided candidate entity_ids", "relation": "SUBSET_OF | VERSION_OF | SNAPSHOT_OF | DERIVED_FROM", "note": "short reason"}
  ],
  "children_to_backfill": [
    {"child_id": "MUST be one of the provided candidate entity_ids", "relation": "SUBSET_OF | VERSION_OF | SNAPSHOT_OF | DERIVED_FROM", "note": "short reason"}
  ]
}

CRITICAL ID RULE: Every `matched_id`, `target_id`, and `child_id` MUST strictly be one of the `entity_id` values present in CANDIDATE EXISTING REGISTRY ROWS above. If no provided candidate is a valid match or parent, output `"action": "UNRELATED_NEW"` with `"matched_id": null` and `"parents": []`.
Note: `granularity_tags` MUST be a non-empty list from ["base", "version", "snapshot", "subset", "derived"] (multi-label allowed, e.g., ["snapshot", "subset"] or ["derived", "subset"]).
"""


_GENERIC_WORDS_RE = re.compile(
    r"\b(?:the|a|an|dataset|datasets|database|databases|benchmark|benchmarks|corpus|data|repository|archive)\b",
    re.IGNORECASE,
)
_VERSION_TOKEN_RE = re.compile(
    r"(?:v?\d{4}(?:[.\-]\d{1,2}){1,2}|v\d+(?:\.\d+)*|\b(?:19|20)\d{2}\b|\b\d+[kmb]\b|\b\d{1,3}\b)",
    re.IGNORECASE,
)
_SUBSET_MARKERS = (
    "mp-20",
    "mp20",
    "mptrj",
    "mp-trj",
    "charge",
    "dft",
    "2d",
    "3d",
    "exp",
    "expt",
    "icsd",
    "alignn",
    "perovskite",
    "perovskites",
    "dielectric",
    "phonon",
    "salex",
    "salexandria",
    "s2ef",
    "is2re",
    "is2rs",
    "1m",
    "2m",
    "200k",
    "discovery",
    "leaderboard",
    "rmd17",
    "trajectory",
    "trajectories",
)


def norm_title(text: str) -> str:
    s = str(text or "").lower().strip()
    s = s.replace("–", "-").replace("—", "-")
    s = re.sub(r"[^\w\s.\-]", " ", s)
    s = _GENERIC_WORDS_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def norm_compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", norm_title(text))


def extract_guardrail_tokens(
    title: str,
    version: Optional[str],
    subset: Optional[str],
) -> Tuple[Set[str], Set[str]]:
    joined = " ".join(x for x in (title, version or "", subset or "") if x).lower()
    joined = joined.replace("–", "-").replace("—", "-")
    # Extract numbers / versions including inside tokens like OC20, MP-20, OMat24, v2023.11.1
    ver_tokens: Set[str] = set()
    for m in re.finditer(r"v?\d{4}(?:[.\-]\d{1,2}){1,2}|\d+[kmb]\b|\d+", joined):
        tok = m.group(0).lstrip("v")
        ver_tokens.add(tok)
    if version:
        ver_tokens.add(str(version).strip().lower().lstrip("v"))

    sub_tokens: Set[str] = set()
    compact = re.sub(r"[^a-z0-9\-]", " ", joined)
    for mk in _SUBSET_MARKERS:
        if re.search(rf"(?:^|[^a-z0-9]){re.escape(mk)}(?:$|[^a-z0-9])", compact):
            sub_tokens.add(mk)
    if subset:
        sub_tokens.add(re.sub(r"\s+", "_", str(subset).strip().lower()))
    return ver_tokens, sub_tokens


class DashScopeEmbedder:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str = "text-embedding-v4",
        batch_size: int = 10,
        timeout: float = 60.0,
    ) -> None:
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.model = model
        self.batch_size = batch_size
        self.api_calls = 0
        self.total_tokens = 0

    def embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        all_vecs: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [t.strip() or "empty" for t in texts[i : i + self.batch_size]]
            for attempt in range(1, 4):
                try:
                    resp = self.client.embeddings.create(model=self.model, input=batch)
                    self.api_calls += 1
                    usage = getattr(resp, "usage", None)
                    if usage is not None:
                        self.total_tokens += int(getattr(usage, "total_tokens", 0) or 0)
                    for item in resp.data:
                        all_vecs.append(item.embedding)
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(1.5 * attempt)
        arr = np.asarray(all_vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms


class HierarchicalDatasetRegistry:
    def __init__(
        self,
        llm_client: OpenAI,
        embedder: DashScopeEmbedder,
        llm_model: str = "qwen-plus",
        sim_threshold: float = 0.62,
        top_k: int = 6,
    ) -> None:
        self.llm_client = llm_client
        self.embedder = embedder
        self.llm_model = llm_model
        self.sim_threshold = sim_threshold
        self.top_k = top_k

        self.rows: List[Dict[str, Any]] = []
        self.id_to_idx: Dict[str, int] = {}
        self.relations: List[Dict[str, Any]] = []
        self._rel_keys: Set[Tuple[str, str, str]] = set()
        self.mentions: List[Dict[str, Any]] = []
        self.audit_log: List[Dict[str, Any]] = []
        self._paper_sets: Dict[str, Set[str]] = {}

        # Dual-view normalized embedding matrices aligned with self.rows
        self.title_vecs: Optional[np.ndarray] = None
        self.desc_vecs: Optional[np.ndarray] = None

        # Telemetry
        self.stats = {
            "total_mentions": 0,
            "l0_exact_hits": 0,
            "l1_skip_new": 0,
            "l2_llm_calls": 0,
            "l2_prompt_tokens": 0,
            "l2_completion_tokens": 0,
            "l2_actions": {a: 0 for a in VALID_ACTIONS},
            "anchor_guard_overrides": 0,
            "out_of_candidate_id_blocked": 0,
        }

    def _next_entity_id(self) -> str:
        n = len(self.rows) + 1
        while f"ds_{n:04d}" in self.id_to_idx:
            n += 1
        return f"ds_{n:04d}"

    def _next_mention_id(self) -> str:
        return f"m_{len(self.mentions) + 1:05d}"

    @staticmethod
    def _row_title_text(row: Dict[str, Any]) -> str:
        aliases = row.get("aliases") or []
        shown = [a for a in aliases[:6] if a]
        return f"{row['canonical_title']} | " + ", ".join(shown)

    @staticmethod
    def _row_desc_text(row: Dict[str, Any]) -> str:
        desc = row.get("canonical_description") or ""
        fam = row.get("family") or ""
        return f"{row['canonical_title']} (family: {fam}): {desc}"

    def load_seeds(self, seed_path: Path) -> None:
        seed_rows = json.loads(seed_path.read_text(encoding="utf-8"))
        for r in seed_rows:
            row = {
                "entity_id": r["entity_id"],
                "canonical_title": r["canonical_title"],
                "family": r["family"],
                "granularity_tags": list(r.get("granularity_tags") or ["base"]),
                "is_family_anchor": bool(r.get("is_family_anchor", False)),
                "version": r.get("version"),
                "subset": r.get("subset"),
                "aliases": list(r.get("aliases") or [r["canonical_title"]]),
                "canonical_description": r.get("canonical_description") or "",
                "disambiguation_note": r.get("disambiguation_note") or "",
                "doc_count": 0,
                "mention_count": 0,
                "is_seed": True,
            }
            self.id_to_idx[row["entity_id"]] = len(self.rows)
            self.rows.append(row)
            self._paper_sets[row["entity_id"]] = set()

        if self.rows:
            t_texts = [self._row_title_text(r) for r in self.rows]
            d_texts = [self._row_desc_text(r) for r in self.rows]
            self.title_vecs = self.embedder.embed(t_texts)
            self.desc_vecs = self.embedder.embed(d_texts)

    def load_existing_state(self, state_dir: Path) -> None:
        """Load an existing completed registry state (datasets, relations, mentions) to resume incrementally."""
        ds_rows = json.loads((state_dir / "datasets.json").read_text(encoding="utf-8"))
        rel_rows = json.loads((state_dir / "dataset_relations.json").read_text(encoding="utf-8"))
        mention_rows = json.loads((state_dir / "dataset_mentions.json").read_text(encoding="utf-8"))

        self.rows = []
        self.id_to_idx = {}
        self._paper_sets = {}
        for r in ds_rows:
            row = dict(r)
            row["aliases"] = list(r.get("aliases") or [r["canonical_title"]])
            row["granularity_tags"] = list(r.get("granularity_tags") or ["base"])
            self.id_to_idx[row["entity_id"]] = len(self.rows)
            self.rows.append(row)
            self._paper_sets[row["entity_id"]] = set()

        self.relations = []
        self._rel_keys = set()
        for rel in rel_rows:
            key = (rel["src_id"], rel["relation"], rel["dst_id"])
            if key not in self._rel_keys:
                self._rel_keys.add(key)
                self.relations.append(dict(rel))

        self.mentions = []
        for m in mention_rows:
            nm = dict(m)
            nm.setdefault("split", "train449")
            self.mentions.append(nm)
            eid = nm["entity_id"]
            if eid in self._paper_sets:
                self._paper_sets[eid].add(nm["paper_id"])

        if self.rows:
            t_texts = [self._row_title_text(r) for r in self.rows]
            d_texts = [self._row_desc_text(r) for r in self.rows]
            self.title_vecs = self.embedder.embed(t_texts)
            self.desc_vecs = self.embedder.embed(d_texts)

    def _append_row(self, row: Dict[str, Any]) -> str:
        eid = row["entity_id"]
        self.id_to_idx[eid] = len(self.rows)
        self.rows.append(row)
        self._paper_sets[eid] = set()
        t_vec = self.embedder.embed([self._row_title_text(row)])
        d_vec = self.embedder.embed([self._row_desc_text(row)])
        if self.title_vecs is None or self.title_vecs.shape[0] == 0:
            self.title_vecs = t_vec
            self.desc_vecs = d_vec
        else:
            self.title_vecs = np.vstack([self.title_vecs, t_vec])
            self.desc_vecs = np.vstack([self.desc_vecs, d_vec])
        return eid

    def _add_relation(self, src_id: str, relation: str, dst_id: str, note: str) -> bool:
        if not src_id or not dst_id or src_id == dst_id:
            return False
        if src_id not in self.id_to_idx or dst_id not in self.id_to_idx:
            return False
        rel = str(relation or "").strip().upper()
        if rel not in VALID_RELATIONS:
            return False
        key = (src_id, rel, dst_id)
        if key in self._rel_keys:
            return False
        self._rel_keys.add(key)
        self.relations.append(
            {
                "src_id": src_id,
                "src_title": self.rows[self.id_to_idx[src_id]]["canonical_title"],
                "relation": rel,
                "dst_id": dst_id,
                "dst_title": self.rows[self.id_to_idx[dst_id]]["canonical_title"],
                "evidence_note": str(note or "").strip(),
            }
        )
        return True

    def _base_or_parent_alias_blocklist(self, exclude_id: Optional[str] = None) -> Set[str]:
        """Collect normalized names of existing base/anchor rows so child rows never pollute aliases with parent bare names."""
        blocked: Set[str] = set()
        for r in self.rows:
            if exclude_id and r["entity_id"] == exclude_id:
                continue
            if "base" in (r.get("granularity_tags") or []) or r.get("is_family_anchor"):
                blocked.add(norm_title(r["canonical_title"]))
                blocked.add(norm_compact(r["canonical_title"]))
                for a in r.get("aliases") or []:
                    blocked.add(norm_title(a))
                    blocked.add(norm_compact(a))
        blocked.discard("")
        return blocked

    def _attach_mention(self, entity_id: str, paper_id: str, item: Dict[str, Any]) -> None:
        row = self.rows[self.id_to_idx[entity_id]]
        is_child_row = "base" not in (row.get("granularity_tags") or [])
        blocked = self._base_or_parent_alias_blocklist(exclude_id=entity_id) if is_child_row else set()
        # Add unseen raw/official aliases (case-insensitive dedup, blocking parent bare names on child rows)
        existing_lower = {a.lower().strip() for a in row["aliases"]}
        for cand in (item.get("raw_title"), item.get("official_name_guess")):
            c = str(cand or "").strip()
            if not c or c.lower() in existing_lower:
                continue
            if is_child_row and (norm_title(c) in blocked or norm_compact(c) in blocked):
                continue
            row["aliases"].append(c)
            existing_lower.add(c.lower())
        if not row["canonical_description"] and item.get("description"):
            row["canonical_description"] = item["description"]

        self._paper_sets[entity_id].add(paper_id)
        row["doc_count"] = len(self._paper_sets[entity_id])
        row["mention_count"] = row.get("mention_count", 0) + 1

        self.mentions.append(
            {
                "mention_id": self._next_mention_id(),
                "paper_id": paper_id,
                "entity_id": entity_id,
                "canonical_title": row["canonical_title"],
                "family": row["family"],
                "raw_title": item["raw_title"],
                "usage_role": item["usage_role"],
                "task_description": item["task_description"],
                "keywords": item["keywords"],
                "evidence_quote": item["evidence_quote"],
            }
        )

    def _try_l0_exact_match(self, item: Dict[str, Any]) -> Optional[str]:
        inc_raw_n = norm_title(item["raw_title"])
        inc_off_n = norm_title(item["official_name_guess"])
        inc_names = {x for x in (inc_raw_n, inc_off_n) if x}
        inc_compacts = {
            norm_compact(item["raw_title"]),
            norm_compact(item["official_name_guess"]),
        }
        inc_compacts.discard("")

        inc_ver = item.get("version_or_snapshot")
        inc_sub = item.get("subset_or_split")
        inc_tags = set(item.get("granularity_tags") or [])
        inc_has_sub_or_snap = bool(inc_sub) or bool(inc_tags & {"snapshot", "subset"})

        for row in self.rows:
            # Never auto-merge a specific dataset onto a family anchor via L0
            if row.get("is_family_anchor") and (inc_ver or inc_sub or (inc_tags - {"base"})):
                continue

            row_alias_list = [row["canonical_title"]] + list(row["aliases"])
            row_aliases_norm = {norm_title(a) for a in row_alias_list}
            row_aliases_compact = {norm_compact(a) for a in row_alias_list}

            matched_alias = None
            for a in row_alias_list:
                na, ca = norm_title(a), norm_compact(a)
                if (na and na in inc_names) or (ca and ca in inc_compacts):
                    matched_alias = a
                    break
            if matched_alias is None:
                continue

            # Guardrail 1: If row is a plain base row and incoming explicitly specifies a NEW version/snapshot/subset, block L0
            row_is_plain_base = "base" in row["granularity_tags"] and not row.get("subset")
            if row_is_plain_base:
                row_ver_all, row_sub_all = extract_guardrail_tokens(
                    " ".join(row_alias_list), row.get("version"), row.get("subset")
                )
                inc_ver_toks, inc_sub_toks = extract_guardrail_tokens(
                    f"{item['raw_title']} {item['official_name_guess']}", inc_ver, inc_sub
                )
                # Block if incoming has any version token NOT already part of this row's own known aliases/version
                if inc_ver_toks - row_ver_all:
                    continue
                # Block if incoming has any subset marker NOT already part of this row
                if inc_sub_toks - row_sub_all:
                    continue
                # Block if incoming explicitly specifies a non-null subset or snapshot tag not on this base row
                if inc_has_sub_or_snap and not (row.get("subset") or "snapshot" in row["granularity_tags"]):
                    continue
                return row["entity_id"]

            # Guardrail 2: Non-base row (existing version/snapshot/subset/derived): require matching version & subset tokens
            row_ver_toks, row_sub_toks = extract_guardrail_tokens(
                " ".join(row_alias_list), row.get("version"), row.get("subset")
            )
            inc_ver_toks, inc_sub_toks = extract_guardrail_tokens(
                f"{item['raw_title']} {item['official_name_guess']}", inc_ver, inc_sub
            )
            if inc_ver_toks and row_ver_toks and not (inc_ver_toks <= row_ver_toks):
                continue
            if inc_sub_toks and row_sub_toks and not (inc_sub_toks <= row_sub_toks):
                continue
            return row["entity_id"]
        return None

    def _recall_candidates(
        self, item: Dict[str, Any]
    ) -> Tuple[List[Dict[str, Any]], float, bool]:
        if not self.rows or self.title_vecs is None or self.desc_vecs is None:
            return [], 0.0, False

        q_title = f"{item['raw_title']} | {item['official_name_guess']}"
        q_desc = f"{item['official_name_guess']} (family: {item['family_hint']}): {item['description']}"
        q_vecs = self.embedder.embed([q_title, q_desc])
        sim_t = self.title_vecs @ q_vecs[0]
        sim_d = self.desc_vecs @ q_vecs[1]
        sim_max = np.maximum(sim_t, sim_d)

        # Cue-based direct lookup using source_hints and family_hint
        hint_terms = [
            norm_title(h)
            for h in ([item.get("family_hint")] + list(item.get("source_hints") or []))
            if h
        ]
        hint_compacts = {norm_compact(h) for h in hint_terms if len(norm_compact(h)) >= 2}
        hint_matched_indices: List[int] = []
        for idx, row in enumerate(self.rows):
            r_terms = {norm_title(row["canonical_title"]), norm_title(row["family"])} | {
                norm_title(a) for a in row["aliases"]
            }
            r_compacts = {norm_compact(t) for t in r_terms if len(norm_compact(t)) >= 2}
            if (set(hint_terms) & r_terms) or (hint_compacts & r_compacts):
                hint_matched_indices.append(idx)

        top_order = np.argsort(-sim_max).tolist()
        selected: List[int] = []
        # Priority 1: base / family_anchor rows whose canonical_title or aliases match hints (never squeezed out by children!)
        base_hint_indices = [
            idx
            for idx in hint_matched_indices
            if ("base" in (self.rows[idx].get("granularity_tags") or []) or self.rows[idx].get("is_family_anchor"))
        ]
        child_hint_indices = [idx for idx in hint_matched_indices if idx not in base_hint_indices]
        for idx in sorted(base_hint_indices, key=lambda i: -float(sim_max[i])):
            if idx not in selected and len(selected) < max(3, self.top_k // 2):
                selected.append(idx)
        for idx in sorted(child_hint_indices, key=lambda i: -float(sim_max[i])):
            if idx not in selected and len(selected) < max(4, self.top_k - 2):
                selected.append(idx)
        for idx in top_order:
            if idx not in selected:
                selected.append(idx)
            if len(selected) >= self.top_k:
                break

        candidates = []
        for idx in selected:
            r = self.rows[idx]
            candidates.append(
                {
                    "entity_id": r["entity_id"],
                    "canonical_title": r["canonical_title"],
                    "family": r["family"],
                    "granularity_tags": r["granularity_tags"],
                    "is_family_anchor": r["is_family_anchor"],
                    "version": r["version"],
                    "subset": r["subset"],
                    "aliases": r["aliases"][:6],
                    "canonical_description": r["canonical_description"][:260],
                    "disambiguation_note": r["disambiguation_note"],
                    "sim_title": round(float(sim_t[idx]), 4),
                    "sim_desc": round(float(sim_d[idx]), 4),
                    "sim_max": round(float(sim_max[idx]), 4),
                    "hint_hit": idx in hint_matched_indices,
                }
            )
        best_sim = float(sim_max[top_order[0]]) if top_order else 0.0
        return candidates, best_sim, bool(hint_matched_indices)

    def _judge_l2(
        self, item: Dict[str, Any], candidates: List[Dict[str, Any]]
    ) -> Tuple[Dict[str, Any], Dict[str, int]]:
        incoming_payload = {
            "raw_title": item["raw_title"],
            "official_name_guess": item["official_name_guess"],
            "family_hint": item["family_hint"],
            "granularity_tags": item["granularity_tags"],
            "version_or_snapshot": item["version_or_snapshot"],
            "subset_or_split": item["subset_or_split"],
            "source_hints": item["source_hints"],
            "description": item["description"],
            "evidence_quote": item["evidence_quote"],
        }
        user_msg = (
            "INCOMING DATASET MENTION:\n"
            + json.dumps(incoming_payload, ensure_ascii=False, indent=2)
            + "\n\nCANDIDATE EXISTING REGISTRY ROWS:\n"
            + json.dumps(candidates, ensure_ascii=False, indent=2)
        )
        for attempt in range(1, 4):
            try:
                resp = self.llm_client.chat.completions.create(
                    model=self.llm_model,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": RESOLUTION_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                )
                content = resp.choices[0].message.content or ""
                parsed = parse_json_object(content)
                usage = resp.usage
                tok = {
                    "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                    "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                }
                return parsed, tok
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * attempt)
        raise RuntimeError("Unreachable")

    def _create_new_row_from_decision(
        self, item: Dict[str, Any], decision: Optional[Dict[str, Any]] = None
    ) -> str:
        d = decision or {}
        eid = self._next_entity_id()
        title = str(d.get("canonical_title") or item["official_name_guess"] or item["raw_title"]).strip()
        family = str(d.get("family") or item["family_hint"] or title).strip()

        raw_tags = d.get("granularity_tags") or item.get("granularity_tags") or ["base"]
        if isinstance(raw_tags, str):
            raw_tags = [raw_tags]
        tags = [t.strip().lower() for t in raw_tags if str(t).strip().lower() in VALID_GRANULARITY_TAGS]
        if not tags:
            tags = list(item.get("granularity_tags") or ["base"])

        ver = d.get("version", item.get("version_or_snapshot"))
        ver = str(ver).strip() if ver not in (None, "", "None", "null") else None
        sub = d.get("subset", item.get("subset_or_split"))
        sub = str(sub).strip() if sub not in (None, "", "None", "null") else None

        is_child_row = "base" not in tags
        blocked = self._base_or_parent_alias_blocklist() if is_child_row else set()
        aliases = []
        seen = set()
        for a in (title, item["official_name_guess"], item["raw_title"]):
            s = str(a or "").strip()
            if not s or s.lower() in seen:
                continue
            # Never let a child/snapshot/subset row copy a bare parent base name into its aliases
            if is_child_row and s != title and (norm_title(s) in blocked or norm_compact(s) in blocked):
                continue
            aliases.append(s)
            seen.add(s.lower())

        row = {
            "entity_id": eid,
            "canonical_title": title,
            "family": family,
            "granularity_tags": tags,
            "is_family_anchor": False,
            "version": ver,
            "subset": sub,
            "aliases": aliases,
            "canonical_description": item.get("description") or "",
            "disambiguation_note": "",
            "doc_count": 0,
            "mention_count": 0,
            "is_seed": False,
        }
        return self._append_row(row)

    def ingest_item(self, paper_id: str, item: Dict[str, Any]) -> Dict[str, Any]:
        self.stats["total_mentions"] += 1

        # L0: exact/alias match with guardrails
        l0_id = self._try_l0_exact_match(item)
        if l0_id is not None:
            self.stats["l0_exact_hits"] += 1
            self._attach_mention(l0_id, paper_id, item)
            audit = {
                "paper_id": paper_id,
                "raw_title": item["raw_title"],
                "path": "L0_EXACT",
                "action": "EXACT_SAME",
                "entity_id": l0_id,
                "canonical_title": self.rows[self.id_to_idx[l0_id]]["canonical_title"],
                "relations_added": [],
                "reason": "Matched canonical_title/alias with matching version & subset guardrails.",
            }
            self.audit_log.append(audit)
            return audit

        # L1: dual-view embedding + hint lookup
        candidates, best_sim, has_hint_hit = self._recall_candidates(item)
        if best_sim < self.sim_threshold and not has_hint_hit:
            self.stats["l1_skip_new"] += 1
            new_id = self._create_new_row_from_decision(item, None)
            self._attach_mention(new_id, paper_id, item)
            audit = {
                "paper_id": paper_id,
                "raw_title": item["raw_title"],
                "path": "L1_SKIP_NEW",
                "action": "UNRELATED_NEW",
                "best_sim": round(best_sim, 4),
                "entity_id": new_id,
                "canonical_title": self.rows[self.id_to_idx[new_id]]["canonical_title"],
                "relations_added": [],
                "reason": f"Max similarity {best_sim:.3f} < {self.sim_threshold} and no hint hit.",
            }
            self.audit_log.append(audit)
            return audit

        # L2: single-call LLM 5-way resolution
        decision, tok = self._judge_l2(item, candidates)
        self.stats["l2_llm_calls"] += 1
        self.stats["l2_prompt_tokens"] += tok["prompt_tokens"]
        self.stats["l2_completion_tokens"] += tok["completion_tokens"]

        cand_id_set = {c["entity_id"] for c in candidates}
        action = str(decision.get("action") or "UNRELATED_NEW").strip().upper()
        if action not in VALID_ACTIONS:
            action = "UNRELATED_NEW"
        matched_id = decision.get("matched_id")
        if matched_id is not None and matched_id not in cand_id_set:
            self.stats["out_of_candidate_id_blocked"] += 1
            matched_id = None
            if action == "EXACT_SAME":
                action = "UNRELATED_NEW"

        # Hard safety guard: never EXACT_SAME merge a concrete version/subset onto a family anchor
        if action == "EXACT_SAME" and matched_id in self.id_to_idx:
            target_row = self.rows[self.id_to_idx[matched_id]]
            if target_row.get("is_family_anchor"):
                self.stats["anchor_guard_overrides"] += 1
                action = "CHILD_OF"
                decision["parents"] = [
                    {
                        "target_id": matched_id,
                        "relation": "VERSION_OF",
                        "note": "Auto-protected family anchor from direct merge.",
                    }
                ]
                matched_id = None

        # Pre-filter parents & children_to_backfill strictly against cand_id_set
        valid_parents = []
        for p in decision.get("parents") or []:
            if not isinstance(p, dict):
                continue
            tid = str(p.get("target_id") or "").strip()
            if tid not in cand_id_set:
                if tid:
                    self.stats["out_of_candidate_id_blocked"] += 1
                continue
            valid_parents.append(p)

        valid_children = []
        for ch in decision.get("children_to_backfill") or []:
            if not isinstance(ch, dict):
                continue
            cid = str(ch.get("child_id") or "").strip()
            if cid not in cand_id_set:
                if cid:
                    self.stats["out_of_candidate_id_blocked"] += 1
                continue
            valid_children.append(ch)

        if action == "CHILD_OF" and not valid_parents:
            action = "UNRELATED_NEW"

        self.stats["l2_actions"][action] += 1
        added_rels: List[Dict[str, str]] = []

        if action == "EXACT_SAME" and matched_id in self.id_to_idx:
            eid = matched_id
            self._attach_mention(eid, paper_id, item)
        else:
            eid = self._create_new_row_from_decision(item, decision)
            self._attach_mention(eid, paper_id, item)

            # Attach parent relations (strictly validated against cand_id_set)
            for p in valid_parents:
                tid = str(p.get("target_id") or "").strip()
                rel = str(p.get("relation") or "SUBSET_OF").strip().upper()
                note = str(p.get("note") or decision.get("reason") or "").strip()
                if self._add_relation(eid, rel, tid, note):
                    added_rels.append({"src_id": eid, "relation": rel, "dst_id": tid})

            # Backfill existing children if PARENT_OF (strictly validated against cand_id_set)
            if action == "PARENT_OF":
                for ch in valid_children:
                    cid = str(ch.get("child_id") or "").strip()
                    rel = str(ch.get("relation") or "SUBSET_OF").strip().upper()
                    note = str(ch.get("note") or decision.get("reason") or "").strip()
                    if self._add_relation(cid, rel, eid, note):
                        added_rels.append({"src_id": cid, "relation": rel, "dst_id": eid})

        audit = {
            "paper_id": paper_id,
            "raw_title": item["raw_title"],
            "path": "L2_LLM",
            "action": action,
            "best_sim": round(best_sim, 4),
            "hint_hit": has_hint_hit,
            "entity_id": eid,
            "canonical_title": self.rows[self.id_to_idx[eid]]["canonical_title"],
            "granularity_tags": self.rows[self.id_to_idx[eid]]["granularity_tags"],
            "relations_added": added_rels,
            "candidates": [
                {
                    "entity_id": c["entity_id"],
                    "canonical_title": c["canonical_title"],
                    "sim_max": c["sim_max"],
                    "hint_hit": c["hint_hit"],
                }
                for c in candidates
            ],
            "reason": str(decision.get("reason") or "").strip(),
            "llm_tokens": tok,
        }
        self.audit_log.append(audit)
        return audit

    def post_pass_audit(self, split_sim_threshold: float = 0.85) -> List[Dict[str, Any]]:
        """Step 2.5: Refresh non-seed canonical titles & detect unlinked high-sim pairs."""
        # 1. Refresh non-seed canonical_title if doc_count >= 2 (prefer concise standard alias)
        for row in self.rows:
            if row.get("is_seed") or row.get("doc_count", 0) < 2:
                continue
            aliases = [a for a in row["aliases"] if a]
            if len(aliases) > 1:
                # Prefer concise standard names (5..40 chars) without verbose multi-clause expansions
                def score_alias(a: str) -> Tuple[int, int]:
                    concise = 1 if 3 <= len(a) <= 40 else 0
                    has_paren = 1 if ("(" in a and ")" in a and len(a) <= 42) else 0
                    return (concise, has_paren * 10 - abs(len(a) - 18))

                best = max(aliases, key=score_alias)
                row["canonical_title"] = best

        # 2. Scan active rows (mention_count > 0) for unlinked high-sim pairs
        active_indices = [i for i, r in enumerate(self.rows) if r.get("mention_count", 0) > 0]
        suspected: List[Dict[str, Any]] = []
        if len(active_indices) < 2 or self.title_vecs is None or self.desc_vecs is None:
            return suspected

        linked_pairs: Set[Tuple[str, str]] = set()
        for rel in self.relations:
            a, b = sorted((rel["src_id"], rel["dst_id"]))
            linked_pairs.add((a, b))

        for pos_i, i in enumerate(active_indices):
            for j in active_indices[pos_i + 1 :]:
                ri, rj = self.rows[i], self.rows[j]
                pair_key = tuple(sorted((ri["entity_id"], rj["entity_id"])))
                if pair_key in linked_pairs:
                    continue
                st = float(np.dot(self.title_vecs[i], self.title_vecs[j]))
                sd = float(np.dot(self.desc_vecs[i], self.desc_vecs[j]))
                sm = max(st, sd)
                if sm >= split_sim_threshold:
                    suspected.append(
                        {
                            "id_a": ri["entity_id"],
                            "title_a": ri["canonical_title"],
                            "id_b": rj["entity_id"],
                            "title_b": rj["canonical_title"],
                            "sim_title": round(st, 4),
                            "sim_desc": round(sd, 4),
                            "sim_max": round(sm, 4),
                        }
                    )
        suspected.sort(key=lambda x: -x["sim_max"])
        return suspected
