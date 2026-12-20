from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

from openai import OpenAI


VALID_GRANULARITY_TAGS = ("base", "version", "snapshot", "subset", "derived")
VALID_USAGE_ROLES = (
    "train_eval",
    "pretrain",
    "benchmark_test",
    "structure_source",
    "new_curated",
)

EXTRACTION_SYSTEM_PROMPT = """You are an expert materials-science literature information extractor.
Your job is to extract ONLY the datasets that are ACTUALLY USED, CURATED, PRETRAINED ON, FINE-TUNED ON, OR EVALUATED ON in the given paper, along with rich task descriptions and fine-grained dataset hierarchy clues.

STRICT INCLUSION / EXCLUSION RULES:
1. INCLUDE a dataset ONLY if the authors actually used it in their study (e.g., training, pretraining, fine-tuning, validation, testing/benchmarking, sourcing initial crystal structures/prototypes, or newly constructing/curating a dataset).
2. EXCLUDE datasets that are ONLY passively mentioned in the Introduction, Background, or Related Work for comparison/context without being used in this paper's experiments or data construction.
3. EXCLUDE pure software/models/DFT codes (e.g., VASP, Quantum ESPRESSO, PyTorch, MACE, EquiformerV2, CHGNet, Robocrystallographer) unless referring to a specific named dataset.
4. NAMED-ENTITY GRANULARITY RULE (CRITICAL — AVOID FRAGMENTATION):
   - Create a separate entry ONLY for NAMED, identifiable datasets, official versions/snapshots, or publicly recognized subsets/benchmarks (e.g., Materials Project, MP-20, MPtrj, sMPtrj, MPF, MP v2023.11.1, Alex-MP-20, Alex-MP-ICSD, OMat24, OMat24-1M, sAlexandria, sAlex25, JARVIS-DFT, JARVIS-DFT 3D, matbench_dielectric, OC22, TextEdge, WBM, QM9, ICSD, or a genuinely new standalone dataset curated by the paper).
   - DO NOT create separate dataset rows for unnamed, ad-hoc paper-internal filtered subsets, fine-tuning label splits, candidate screening pools, or ablation subgroups (e.g., "605,000 structures with DFT magnetic density labels", "42,000 structures with bandgap labels", "5,000 labelled structures", "MP candidate set (14,375 stable non-metals)", "Tables S3-S8 ablation subgroups", "TaCr2O6 and other ICSD structures").
   - Instead, fold such ad-hoc filtered/fine-tuning/ablation usage into the NAMED source dataset entry (e.g., Alex-MP-ICSD, Materials Project v2023.11.1, ICSD, or the paper's main curated dataset) and describe the filtering/property-labeling/ablation task inside `task_description`.
   - Do NOT emit duplicate entries in the same paper for mere spelling variants of the same dataset (e.g., merge "JARVIS-DFT 3D" and "dft_3d" into ONE entry).
5. Every extracted entry MUST include `evidence_quote`: one verbatim sentence or clause from the paper proving this dataset was actually used.

SCHEMA (return ONLY valid JSON, no markdown fences if possible, no extra commentary):
{
  "datasets_used": true,
  "datasets": [
    {
      "raw_title": "Exact name as written in the paper (e.g., MP-20, OC22, MP v2023.11.1, Alex-MP-20, Materials Project)",
      "official_name_guess": "Clean canonical name if obvious (e.g., Open Catalyst 2022 (OC22), Materials Project, JARVIS-DFT)",
      "family_hint": "Top-level L1 dataset family (e.g., Materials Project, Open Catalyst Project (OC), Alexandria, JARVIS, Matbench, OQMD, ICSD, OMat24, etc.)",
      "granularity_tags": ["subset"],
      "version_or_snapshot": null,
      "subset_or_split": "mp-20 (<=20 atoms)",
      "source_hints": ["Materials Project"],
      "usage_role": "train_eval",
      "description": "25-50 words describing dataset scale, data modality (DFT vs experimental), and covered chemical/structural space.",
      "task_description": "25-50 words describing the SPECIFIC task in this paper.",
      "keywords": ["3 to 6 concise domain/task keywords"],
      "evidence_quote": "Verbatim quote from paper proving actual usage."
    }
  ]
}

FIELD-BY-FIELD RULES:
- DO NOT output any `link` or URL field.
- `granularity_tags`: MUST be a non-empty JSON list chosen from ["base", "version", "snapshot", "subset", "derived"].
  * Multiple tags are ENCOURAGED whenever a dataset combines multiple granularities!
  * Examples:
    - Plain "Materials Project" -> ["base"]
    - "OC20" or "OC22" -> ["version"]
    - "Materials Project v2023.11.1" or "MP-2018.6.1" -> ["snapshot"]
    - "MP-20" or "MPtrj" or "JARVIS-DFT" or "sAlexandria" or "OMat24-1M" -> ["subset"]
    - "MP-v2023-20" (dated snapshot + <=20 atom subset) -> ["snapshot", "subset"]
    - "Alex-MP-20" (merged from Alexandria + MP, <=20 atoms) -> ["derived", "subset"]
    - "TextEdge" or "MP-20-Charge" -> ["derived"]
- `official_name_guess`: Clean, CONCISE standard name as used in literature (e.g., "Alex-MP-20", "MPtrj", "Open Catalyst 2022 (OC22)", "Materials Project v2023.11.1", "JARVIS-DFT 3D"). For snapshots/subsets, include the version/subset qualifier in `official_name_guess` (do NOT put the bare parent name "Materials Project" as `official_name_guess` for "Materials Project v2023.11.1"). Do NOT invent verbose multi-clause descriptive titles.
- `version_or_snapshot`: string for explicit release/year/date/version (e.g., "20", "22", "2023.11.1", "2018.6.1"), else null.
- `subset_or_split`: string for explicit subset/split/filter (e.g., "mp-20", "trajectory", "dft", "1m", "perovskites", "exp", "s2ef"), else null.
- `source_hints`: JSON list of parent/upstream dataset names ONLY WHEN EXPLICITLY STATED IN THE PAPER TEXT that this dataset is a version, snapshot, subset, or derived from those upstream databases (e.g., ["Alexandria", "Materials Project"] for Alex-MP-20; ["Materials Project"] for MP-20 or MPtrj; [] if standalone or not explicitly stated). NEVER guess an upstream database not supported by the paper text.
- `usage_role`: one of ["train_eval", "pretrain", "benchmark_test", "structure_source", "new_curated"].
- `task_description` (CRITICAL — MUST REFLECT CONCRETE TASK FEATURES WITH ZERO NAME LEAKAGE):
  * 25–50 words, concise active verb-object phrasing (e.g., "Training and benchmarking equivariant graph neural networks to predict ...").
  * NEVER start with "This dataset is used for..." or "The task involves...".
  * STRICT ANTI-LEAKAGE RULE:
    - NEVER include ANY dataset/database/benchmark name or acronym in `task_description` — neither this dataset NOR any other dataset (e.g., NO "Materials Project", "MP", "MP-20", "MPtrj", "OC22", "OMat24", "WBM", "Alexandria", "Matbench", "ICSD", "JARVIS", "Alex-MP-ICSD", "dft_3d").
    - NEVER include ANY paper-specific coined model/framework/method name or acronym (including the new model proposed in the paper's title/abstract, e.g., NO "MatterGen", "MatterGen-MP", "GemNet-OC", "LLM-Prop", "SpbNet", "CSLLM", "CHGNet", "MACE", "EquiformerV2"). Always use generic paradigm terms instead (e.g., "diffusion-based crystal generative model", "equivariant graph neural network", "multimodal porous-material foundation model", "universal machine learning interatomic potential", "large language model").
  * MUST explicitly reflect all applicable task features mentioned in the paper (avoid vague phrases like "predicting material properties"):
    1) Task paradigm / learning setup (e.g., property regression, binary classification, inverse crystal generation, universal MLIP pretraining, fine-tuning, OOD generalization benchmarking, active-learning screening, LLM question answering);
    2) Input representation (e.g., 3D crystal structure, unrelaxed adsorbate-slab geometry, composition-only descriptors, natural language text descriptions);
    3) Target physical/chemical properties or outputs (e.g., formation energy, PBE/experimental band gap, dielectric tensor, OER adsorption energy, atomic forces/stresses, elastic moduli, bulk modulus, magnetic density, ionic conductivity);
    4) Material system / domain scope (e.g., inorganic bulk crystals, ABX3 perovskites, transition-metal oxide catalyst slabs, 2D monolayers, solid-state electrolytes).
- If a paper uses NO datasets at all, return {"datasets_used": false, "datasets": []}.
"""


def parse_json_object(raw: str) -> Dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        snippet = text[start : end + 1]
        snippet = re.sub(r"//.*$", "", snippet, flags=re.MULTILINE)
        obj = json.loads(snippet, strict=False)
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not parse JSON object from response: {text[:240]}")


_ACRONYM_HINTS = {
    "materials project": ("materials project", "mp-", "mp ", "(mp)", "mp20", "mptrj", "mpf"),
    "open catalyst project": ("open catalyst", "oc20", "oc22", "oc25", "ocp"),
    "open quantum materials database": ("open quantum materials", "oqmd"),
    "inorganic crystal structure database": ("inorganic crystal structure", "icsd"),
    "crystallography open database": ("crystallography open database", "cod"),
    "wang-botti-marques": ("wang-botti-marques", "wbm"),
    "computational 2d materials database": ("computational 2d materials", "c2db"),
    "materials cloud three-dimensional crystals database": ("materials cloud", "mc3d"),
    "open materials 2024": ("open materials 2024", "omat24"),
    "hybrid organic-inorganic perovskite": ("hybrid organic-inorganic perovskite", "hoip"),
    "hypothetical mof database": ("hypothetical mof", "hmof"),
    "kingsbury experimental formation energy": ("kingsbury", "kefe"),
    "experimental formation energy": ("experimental formation energy", "efe"),
}


def _term_grounded_in_text(term: str, paper_text_lower: str) -> bool:
    t = str(term or "").strip().lower()
    if not t:
        return False
    if t in paper_text_lower:
        return True
    # Also check acronym in parentheses e.g. "Open Catalyst Project (OC)" -> "oc"
    m = re.search(r"\(([^)]{2,15})\)", t)
    if m and re.search(rf"(?<![a-z0-9]){re.escape(m.group(1).strip())}(?![a-z0-9])", paper_text_lower):
        return True
    # Check well-known base aliases
    for key, variants in _ACRONYM_HINTS.items():
        if key in t:
            for v in variants:
                if v in paper_text_lower:
                    return True
    # Check main stem before parentheses
    stem = re.sub(r"\([^)]*\)", "", t).strip()
    if len(stem) >= 4 and stem in paper_text_lower:
        return True
    return False


def ground_dataset_hints(item: Dict[str, Any], paper_text: str) -> Dict[str, Any]:
    """Deterministically strip hallucinated source_hints / family_hint not present in the paper text."""
    low = paper_text.lower()
    grounded_sources = [s for s in (item.get("source_hints") or []) if _term_grounded_in_text(s, low)]
    item["source_hints"] = grounded_sources
    fam = str(item.get("family_hint") or "").strip()
    if fam and not _term_grounded_in_text(fam, low):
        item["family_hint"] = item["official_name_guess"] or item["raw_title"]
    return item


def _sanitize_dataset_item(item: Dict[str, Any], paper_text: str = "") -> Dict[str, Any]:
    raw_title = str(item.get("raw_title") or item.get("title") or "").strip()
    official = str(item.get("official_name_guess") or raw_title).strip()
    family_hint = str(item.get("family_hint") or official or raw_title).strip()

    raw_tags = item.get("granularity_tags")
    if isinstance(raw_tags, str):
        raw_tags = [raw_tags]
    if not isinstance(raw_tags, list):
        raw_tags = []
    tags = []
    for t in raw_tags:
        ts = str(t).strip().lower()
        if ts in VALID_GRANULARITY_TAGS and ts not in tags:
            tags.append(ts)
    if not tags:
        tags = ["base"]

    ver = item.get("version_or_snapshot")
    ver = str(ver).strip() if ver not in (None, "", "None", "null") else None

    sub = item.get("subset_or_split")
    sub = str(sub).strip() if sub not in (None, "", "None", "null") else None

    src = item.get("source_hints")
    if isinstance(src, str):
        src = [src] if src.strip() and src.strip().lower() not in ("none", "null") else []
    if not isinstance(src, list):
        src = []
    source_hints = []
    for s in src:
        ss = str(s).strip()
        if ss and ss.lower() not in ("none", "null") and ss not in source_hints:
            source_hints.append(ss)

    role = str(item.get("usage_role") or "train_eval").strip().lower()
    if role not in VALID_USAGE_ROLES:
        role = "train_eval"

    kws = item.get("keywords")
    if isinstance(kws, str):
        kws = [w.strip() for w in kws.split(",") if w.strip()]
    if not isinstance(kws, list):
        kws = []
    keywords = [str(w).strip() for w in kws if str(w).strip()][:8]

    cleaned = {
        "raw_title": raw_title,
        "official_name_guess": official,
        "family_hint": family_hint,
        "granularity_tags": tags,
        "version_or_snapshot": ver,
        "subset_or_split": sub,
        "source_hints": source_hints,
        "usage_role": role,
        "description": str(item.get("description") or "").strip(),
        "task_description": str(item.get("task_description") or "").strip(),
        "keywords": keywords,
        "evidence_quote": str(item.get("evidence_quote") or "").strip(),
    }
    if paper_text:
        ground_dataset_hints(cleaned, paper_text)
    return cleaned


class SingleTurnExtractor:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str = "qwen-plus",
        temperature: float = 0.0,
        timeout: float = 180.0,
        max_retries: int = 3,
    ) -> None:
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries

    def extract_one(self, paper_meta: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        cache_file = out_dir / f"{paper_meta['fingerprint']}.json"
        if cache_file.is_file():
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            # Always re-apply deterministic text grounding on cached extractions
            for ds in data.get("datasets") or []:
                ground_dataset_hints(ds, paper_meta["text"])
            data["cached"] = True
            return data

        user_prompt = (
            f"Paper ID / Title: {paper_meta['paper_id']}\n\n"
            f"Paper Text:\n{paper_meta['text']}"
        )

        last_err = None
        t0 = time.perf_counter()
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                content = resp.choices[0].message.content or ""
                parsed = parse_json_object(content)
                usage = resp.usage
                raw_list = parsed.get("datasets") or []
                if isinstance(raw_list, dict):
                    raw_list = [raw_list]
                cleaned = [
                    _sanitize_dataset_item(x, paper_text=paper_meta["text"])
                    for x in raw_list
                    if isinstance(x, dict) and str(x.get("raw_title") or x.get("title") or "").strip()
                ]
                result = {
                    "paper_id": paper_meta["paper_id"],
                    "filename": paper_meta["filename"],
                    "fingerprint": paper_meta["fingerprint"],
                    "page_count": paper_meta["page_count"],
                    "raw_chars": paper_meta["raw_chars"],
                    "clean_chars": paper_meta["clean_chars"],
                    "trimmed_ref_chars": paper_meta["trimmed_ref_chars"],
                    "preserved_tail_chars": paper_meta["preserved_tail_chars"],
                    "datasets_used": bool(parsed.get("datasets_used", len(cleaned) > 0)) and len(cleaned) > 0,
                    "datasets": cleaned,
                    "llm_usage": {
                        "model": self.model,
                        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
                        "elapsed_sec": round(time.perf_counter() - t0, 2),
                    },
                }
                cache_file.write_text(
                    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                result["cached"] = False
                return result
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(2.0 * attempt)
        raise RuntimeError(f"Extraction failed for {paper_meta['paper_id']}: {last_err}")

    def extract_batch(
        self,
        paper_metas: List[Dict[str, Any]],
        out_dir: Path,
        workers: int = 4,
        allow_failures: bool = False,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
        results_by_fp: Dict[str, Dict[str, Any]] = {}
        failures: List[Dict[str, str]] = []
        done_count = 0
        total = len(paper_metas)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as exe:
            fut_map = {
                exe.submit(self.extract_one, pm, out_dir): pm for pm in paper_metas
            }
            for fut in as_completed(fut_map):
                pm = fut_map[fut]
                done_count += 1
                try:
                    res = fut.result()
                    results_by_fp[pm["fingerprint"]] = res
                    u = res["llm_usage"]
                    tag = "CACHE" if res.get("cached") else f"{u['elapsed_sec']}s"
                    print(
                        f"[Step 1 {done_count:3d}/{total}] {pm['paper_id'][:50]:<50} | ds={len(res['datasets']):2d} "
                        f"| in={u['prompt_tokens']:5d} out={u['completion_tokens']:4d} | {tag}",
                        flush=True,
                    )
                except Exception as exc:
                    if not allow_failures:
                        raise
                    failures.append({"paper_id": pm["paper_id"], "stage": "step1_extract", "error": str(exc)})
                    print(
                        f"[Step 1 {done_count:3d}/{total}] FAILED {pm['paper_id'][:50]}: {exc}",
                        flush=True,
                    )
        # Preserve exact requested paper order for Step 2!
        ordered = [results_by_fp[pm["fingerprint"]] for pm in paper_metas if pm["fingerprint"] in results_by_fp]
        return ordered, failures
