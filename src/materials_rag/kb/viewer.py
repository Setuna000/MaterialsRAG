#!/usr/bin/env python3
"""
Generate a 100% self-contained, zero-dependency interactive HTML5 Canvas
visualization workbench for the Hierarchical Scientific Dataset Knowledge Graph.

Usage:
    materials-rag visualize --kb-dir kb/train449 --out-html kb/train449/graph_viewer.html
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import networkx as nx


def build_graph_payload(kb_dir: Path) -> Dict[str, Any]:
    meta = json.loads((kb_dir / "kb_meta.json").read_text(encoding="utf-8"))
    datasets = json.loads((kb_dir / "datasets.json").read_text(encoding="utf-8"))
    relations = json.loads((kb_dir / "dataset_relations.json").read_text(encoding="utf-8"))
    mentions = json.loads((kb_dir / "dataset_mentions.json").read_text(encoding="utf-8"))
    G = nx.read_graphml(kb_dir / "hierarchical_kg.graphml")

    # Compact datasets
    ds_out: List[Dict[str, Any]] = []
    for r in datasets:
        tags = r.get("granularity_tags") or ["base"]
        if r.get("is_family_anchor"):
            primary_gran = "anchor"
        elif "snapshot" in tags:
            primary_gran = "snapshot"
        elif "subset" in tags:
            primary_gran = "subset"
        elif "version" in tags and "base" not in tags:
            primary_gran = "version"
        elif "derived" in tags:
            primary_gran = "derived"
        else:
            primary_gran = "base"
        ds_out.append(
            {
                "id": r["entity_id"],
                "title": r["canonical_title"],
                "family": r["family"],
                "tags": tags,
                "gran": primary_gran,
                "anchor": bool(r.get("is_family_anchor")),
                "version": r.get("version"),
                "subset": r.get("subset"),
                "aliases": (r.get("aliases") or [])[:12],
                "doc_count": int(r.get("doc_count", 0)),
                "mention_count": int(r.get("mention_count", 0)),
                "is_seed": bool(r.get("is_seed")),
                "desc": (r.get("canonical_description") or "")[:500],
            }
        )

    # Compact lineage relations (keep forward child -> parent direction)
    rel_out: List[Dict[str, Any]] = []
    up_weights = {"SNAPSHOT_OF": 0.60, "SUBSET_OF": 0.45, "VERSION_OF": 0.35, "DERIVED_FROM": 0.25}
    for rel in relations:
        rt = rel["relation"]
        rel_out.append(
            {
                "src": rel["src_id"],
                "dst": rel["dst_id"],
                "type": rt,
                "w_up": up_weights.get(rt, 0.25),
                "w_down": 0.10,
                "note": (rel.get("evidence_note") or "")[:360],
            }
        )

    # Compact task mentions
    mentions_out: List[Dict[str, Any]] = []
    for m in mentions:
        mentions_out.append(
            {
                "id": m["mention_id"],
                "ds": m["entity_id"],
                "paper": m["paper_id"],
                "role": m.get("usage_role") or "train_eval",
                "task": (m.get("task_description") or "")[:420],
                "kw": (m.get("keywords") or [])[:8],
                "quote": (m.get("evidence_quote") or "")[:240],
            }
        )

    # Undirected deduplicated SIMILAR_TASK edges from GraphML
    sim_edges_out: List[Dict[str, Any]] = []
    seen_pairs = set()
    for u, v, d in G.edges(data=True):
        if d.get("edge_type") == "SIMILAR_TASK":
            pair = (u, v) if u < v else (v, u)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            sim_edges_out.append(
                {
                    "u": u,
                    "v": v,
                    "w": round(float(d.get("weight", 0.7)), 3),
                }
            )

    # Family summary ranked by (has_relations, total_docs, member_count)
    fam_members: Dict[str, List[Dict[str, Any]]] = {}
    for d in ds_out:
        fam_members.setdefault(d["family"], []).append(d)
    rel_nodes = {r["src"] for r in rel_out} | {r["dst"] for r in rel_out}
    fam_list = []
    for fam, members in fam_members.items():
        n_rel = sum(1 for m in members if m["id"] in rel_nodes)
        tot_docs = sum(m["doc_count"] for m in members)
        fam_list.append(
            {
                "family": fam,
                "count": len(members),
                "rel_count": n_rel,
                "total_docs": tot_docs,
            }
        )
    fam_list.sort(key=lambda x: (-int(x["count"] > 1), -x["count"], -x["total_docs"]))

    rel_counts = dict(Counter(r["type"] for r in rel_out))
    gran_counts = dict(Counter(d["gran"] for d in ds_out))

    return {
        "meta": meta,
        "rel_counts": rel_counts,
        "gran_counts": gran_counts,
        "families": fam_list,
        "datasets": ds_out,
        "relations": rel_out,
        "mentions": mentions_out,
        "sim_edges": sim_edges_out,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>H-APT-KATS 分层科学数据集知识图谱可视化工作台</title>
<style>
  :root {
    --bg: #f8fafc;
    --panel: #ffffff;
    --panel-alt: #f1f5f9;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
    --accent: #2563eb;
    --accent-soft: #dbeafe;
    --canvas-bg: #fafcff;
    --grid-dot: #e2e8f0;
    --shadow: 0 4px 18px rgba(15, 23, 42, 0.08);
  }
  body.dark {
    --bg: #0b1120;
    --panel: #111827;
    --panel-alt: #1e293b;
    --border: #263248;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #60a5fa;
    --accent-soft: #1e3a5f;
    --canvas-bg: #090e1a;
    --grid-dot: #1e293b;
    --shadow: 0 6px 24px rgba(0, 0, 0, 0.45);
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg); color: var(--text); font-size: 13px;
  }
  .app {
    display: grid;
    grid-template-rows: 52px 1fr;
    grid-template-columns: 300px 1fr 370px;
    width: 100vw; height: 100vh;
  }
  /* Header */
  header {
    grid-column: 1 / 4;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 16px; gap: 12px; z-index: 20;
  }
  .brand {
    display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px;
    white-space: nowrap;
  }
  .brand-badge {
    background: linear-gradient(135deg, #2563eb, #7c3aed);
    color: #fff; padding: 3px 8px; border-radius: 6px; font-size: 11px; font-weight: 700;
    letter-spacing: 0.4px;
  }
  .mode-tabs {
    display: flex; background: var(--panel-alt); padding: 3px; border-radius: 8px; gap: 3px;
    border: 1px solid var(--border);
  }
  .mode-tab {
    border: none; background: transparent; color: var(--muted);
    padding: 6px 12px; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 12.5px;
    transition: all 0.15s;
  }
  .mode-tab.active {
    background: var(--panel); color: var(--accent); box-shadow: 0 1px 4px rgba(0,0,0,0.08);
  }
  .header-actions {
    display: flex; align-items: center; gap: 8px;
  }
  .btn {
    border: 1px solid var(--border); background: var(--panel); color: var(--text);
    padding: 5px 10px; border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: 500;
    transition: all 0.15s;
  }
  .btn:hover { border-color: var(--accent); color: var(--accent); }
  .btn-primary {
    background: var(--accent); border-color: var(--accent); color: #fff;
  }
  .btn-primary:hover { opacity: 0.9; color: #fff; }

  /* Sidebars */
  .sidebar-left {
    background: var(--panel); border-right: 1px solid var(--border);
    overflow-y: auto; padding: 12px 14px; display: flex; flex-direction: column; gap: 14px;
  }
  .sidebar-right {
    background: var(--panel); border-left: 1px solid var(--border);
    overflow-y: auto; padding: 14px 16px; display: flex; flex-direction: column; gap: 12px;
  }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px;
  }
  .kpi {
    background: var(--panel-alt); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px;
  }
  .kpi-val { font-size: 17px; font-weight: 800; color: var(--text); line-height: 1.2; }
  .kpi-lbl { font-size: 11px; color: var(--muted); margin-top: 2px; }

  .sec-title {
    font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px;
    color: var(--muted); margin-bottom: 6px; display: flex; align-items: center; justify-content: space-between;
  }
  .search-wrap { position: relative; }
  .search-input {
    width: 100%; padding: 8px 10px; border-radius: 7px;
    border: 1px solid var(--border); background: var(--panel-alt); color: var(--text);
    font-size: 12.5px; outline: none;
  }
  .search-input:focus { border-color: var(--accent); background: var(--panel); }
  .search-results {
    position: absolute; top: 38px; left: 0; right: 0; max-height: 260px; overflow-y: auto;
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    box-shadow: var(--shadow); z-index: 50; display: none;
  }
  .search-item {
    padding: 7px 10px; cursor: pointer; border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center; gap: 6px;
  }
  .search-item:hover { background: var(--accent-soft); }
  .search-item:last-child { border-bottom: none; }

  .check-list { display: flex; flex-direction: column; gap: 5px; }
  .check-row {
    display: flex; align-items: center; justify-content: space-between;
    font-size: 12px; cursor: pointer; user-select: none; padding: 2px 0;
  }
  .check-row label { display: flex; align-items: center; gap: 7px; cursor: pointer; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
  .line-swatch { width: 16px; height: 3px; border-radius: 2px; display: inline-block; flex-shrink: 0; }
  .pill {
    font-size: 10.5px; padding: 1px 6px; border-radius: 999px;
    background: var(--panel-alt); color: var(--muted); border: 1px solid var(--border);
    font-weight: 600;
  }
  select.control-select {
    width: 100%; padding: 7px 8px; border-radius: 7px;
    border: 1px solid var(--border); background: var(--panel-alt); color: var(--text);
    font-size: 12.5px; outline: none;
  }
  .range-row { display: flex; align-items: center; gap: 8px; }
  .range-row input { flex: 1; }

  .fam-chips {
    display: flex; flex-wrap: wrap; gap: 5px; max-height: 155px; overflow-y: auto;
  }
  .fam-chip {
    padding: 4px 8px; border-radius: 6px; border: 1px solid var(--border);
    background: var(--panel-alt); color: var(--text); font-size: 11.5px; cursor: pointer;
    transition: all 0.12s;
  }
  .fam-chip:hover, .fam-chip.active {
    background: var(--accent); color: #fff; border-color: var(--accent);
  }

  /* Canvas Stage */
  .stage {
    position: relative; background: var(--canvas-bg); overflow: hidden;
  }
  canvas#graphCanvas {
    width: 100%; height: 100%; display: block; cursor: grab;
  }
  canvas#graphCanvas.dragging { cursor: grabbing; }
  .canvas-hud-top {
    position: absolute; top: 12px; left: 14px; right: 14px;
    display: flex; justify-content: space-between; align-items: flex-start; pointer-events: none;
  }
  .hud-badge {
    pointer-events: auto;
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 6px 11px; box-shadow: var(--shadow); font-size: 12px; color: var(--muted);
    display: flex; align-items: center; gap: 10px;
  }
  .hud-badge strong { color: var(--text); }
  .canvas-controls {
    position: absolute; bottom: 14px; right: 14px;
    display: flex; gap: 6px; z-index: 10;
  }
  .canvas-legend {
    position: absolute; bottom: 14px; left: 14px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 11px; box-shadow: var(--shadow); font-size: 11px;
    display: flex; flex-wrap: wrap; gap: 10px; max-width: 72%;
  }
  .legend-item { display: flex; align-items: center; gap: 5px; color: var(--muted); }
  .tooltip {
    position: absolute; pointer-events: none; z-index: 60;
    background: rgba(15, 23, 42, 0.95); color: #f8fafc;
    padding: 8px 11px; border-radius: 8px; font-size: 11.5px; max-width: 320px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.3); display: none; line-height: 1.45;
  }

  /* Inspector */
  .insp-card {
    background: var(--panel-alt); border: 1px solid var(--border);
    border-radius: 9px; padding: 10px 12px;
  }
  .insp-title { font-size: 15px; font-weight: 800; line-height: 1.35; margin: 0 0 6px 0; }
  .badge-row { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 8px; }
  .tag-badge {
    font-size: 11px; font-weight: 600; padding: 2px 7px; border-radius: 5px; color: #fff;
  }
  .rel-item, .mention-item {
    border: 1px solid var(--border); background: var(--panel);
    border-radius: 7px; padding: 8px 10px; margin-bottom: 7px;
  }
  .rel-item { cursor: pointer; transition: border-color 0.12s; }
  .rel-item:hover { border-color: var(--accent); }
  .rel-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; margin-bottom: 4px; }
  .rel-note { font-size: 11.5px; color: var(--muted); line-height: 1.4; }
  .mention-paper { font-size: 11px; color: var(--accent); font-weight: 600; word-break: break-word; }
  .mention-task { font-size: 12px; line-height: 1.45; margin-top: 4px; color: var(--text); }
  .mention-quote {
    font-size: 11px; color: var(--muted); margin-top: 5px; padding-left: 8px;
    border-left: 2px solid var(--border); font-style: italic;
  }
  .empty-state {
    color: var(--muted); font-size: 12.5px; line-height: 1.6;
    background: var(--panel-alt); border: 1px dashed var(--border);
    border-radius: 9px; padding: 14px;
  }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <span class="brand-badge">H-APT-KATS</span>
      <span>材料科学分层数据集知识图谱（train449）</span>
    </div>
    <div class="mode-tabs">
      <button class="mode-tab active" data-mode="lineage">1. 层级血缘全景</button>
      <button class="mode-tab" data-mode="family">2. 单家族深潜 + 任务图</button>
      <button class="mode-tab" data-mode="hetero">3. 三层异构图子图</button>
    </div>
    <div class="header-actions">
      <button class="btn" id="btnToggleLabels">标签: 智能</button>
      <button class="btn" id="btnTheme">深色模式</button>
      <button class="btn btn-primary" id="btnExportPng">导出 PNG</button>
    </div>
  </header>

  <aside class="sidebar-left">
    <div class="kpi-grid" id="kpiGrid"></div>

    <div>
      <div class="sec-title">快速定位数据集 / 家族 / 别名</div>
      <div class="search-wrap">
        <input class="search-input" id="searchInput" placeholder="输入如 Materials Project, MP-20, OC20, JARVIS..." />
        <div class="search-results" id="searchResults"></div>
      </div>
    </div>

    <div id="modeControls"></div>

    <div>
      <div class="sec-title">血缘与图谱边筛选</div>
      <div class="check-list" id="edgeFilters"></div>
    </div>

    <div>
      <div class="sec-title">节点粒度类型</div>
      <div class="check-list" id="granFilters"></div>
    </div>

    <div>
      <div class="sec-title"><span>高频多层级家族（点击深潜）</span></div>
      <div class="fam-chips" id="famChips"></div>
    </div>
  </aside>

  <main class="stage">
    <canvas id="graphCanvas"></canvas>
    <div class="canvas-hud-top">
      <div class="hud-badge" id="viewStats">加载中...</div>
      <div class="hud-badge">滚轮缩放 · 拖拽平移/节点 · 单击看详情 · 双击深潜家族</div>
    </div>
    <div class="canvas-legend" id="canvasLegend"></div>
    <div class="canvas-controls">
      <button class="btn" id="btnZoomIn">＋</button>
      <button class="btn" id="btnZoomOut">－</button>
      <button class="btn" id="btnFit">自适应居中</button>
      <button class="btn" id="btnReLayout">重新布局</button>
    </div>
    <div class="tooltip" id="tooltip"></div>
  </main>

  <aside class="sidebar-right" id="inspector">
    <div class="empty-state">
      <strong>点击左侧画布中的任意节点或边</strong>，即可查看：<br/><br/>
      • <strong>数据集节点</strong>：规范名称、家族、多标签粒度、全部别名、父子血缘及 LLM 判定依据（<code>evidence_note</code>）、以及挂接的全部论文任务明细。<br/>
      • <strong>任务节点（Task）</strong>：所属论文、<code>usage_role</code>、完整任务描述、关键词与跨数据集 <code>SIMILAR_TASK</code> 桥梁边。<br/>
      • <strong>血缘边</strong>：有向非对称权重（子→父强汇聚 vs 父→子弱传导）与抽取证据。
    </div>
  </aside>
</div>

<script>
const GRAPH_DATA = __GRAPH_DATA_JSON__;

// Color palette
const GRAN_COLORS = {
  base:     { color: '#2563eb', label: 'Base 基座库' },
  anchor:   { color: '#0f766e', label: 'Family Anchor 家族锚点' },
  subset:   { color: '#0ea5e9', label: 'Subset 子集' },
  snapshot: { color: '#7c3aed', label: 'Snapshot 日期快照' },
  version:  { color: '#ea580c', label: 'Version 独立版本' },
  derived:  { color: '#16a34a', label: 'Derived 衍生数据集' },
  task:     { color: '#f59e0b', label: 'Task 任务节点' },
  doc:      { color: '#64748b', label: 'Document 论文节点' },
};

const EDGE_COLORS = {
  SNAPSHOT_OF:  { color: '#7c3aed', label: 'SNAPSHOT_OF (快照→母库, w=0.60)' },
  SUBSET_OF:    { color: '#2563eb', label: 'SUBSET_OF (子集→母库, w=0.45)' },
  VERSION_OF:   { color: '#ea580c', label: 'VERSION_OF (版本→家族, w=0.35)' },
  DERIVED_FROM: { color: '#16a34a', label: 'DERIVED_FROM (衍生→源库, w=0.25)' },
  SIMILAR_TASK: { color: '#f59e0b', label: 'SIMILAR_TASK (任务相似桥)' },
  HAS_TASK:     { color: '#94a3b8', label: 'HAS_TASK (数据集↔任务)' },
  IN_DOC:       { color: '#cbd5e1', label: 'IN_DOC (任务↔论文)' },
};

const ROLE_COLORS = {
  train_eval: '#2563eb',
  structure_source: '#0891b2',
  benchmark_test: '#7c3aed',
  pretrain: '#d97706',
  new_curated: '#16a34a',
};

// Indexes
const dsById = new Map(GRAPH_DATA.datasets.map(d => [d.id, d]));
const mentionsByDs = new Map();
const mentionById = new Map();
for (const m of GRAPH_DATA.mentions) {
  mentionById.set(m.id, m);
  if (!mentionsByDs.has(m.ds)) mentionsByDs.set(m.ds, []);
  mentionsByDs.get(m.ds).push(m);
}
const parentsByDs = new Map();
const childrenByDs = new Map();
const relNodeSet = new Set();
for (const r of GRAPH_DATA.relations) {
  relNodeSet.add(r.src);
  relNodeSet.add(r.dst);
  if (!parentsByDs.has(r.src)) parentsByDs.set(r.src, []);
  parentsByDs.get(r.src).push(r);
  if (!childrenByDs.has(r.dst)) childrenByDs.set(r.dst, []);
  childrenByDs.get(r.dst).push(r);
}
const simAdj = new Map();
for (const e of GRAPH_DATA.sim_edges) {
  if (!simAdj.has(e.u)) simAdj.set(e.u, []);
  if (!simAdj.has(e.v)) simAdj.set(e.v, []);
  simAdj.get(e.u).push({ other: e.v, w: e.w });
  simAdj.get(e.v).push({ other: e.u, w: e.w });
}

// App State
const state = {
  mode: 'lineage', // 'lineage' | 'family' | 'hetero'
  onlyLineageConnected: true,
  minDocCount: 1,
  selectedFamily: 'Materials Project',
  expandTasksInFamily: true,
  expandSimBridgeInFamily: true,
  expandDocsInFamily: false,
  heteroTopN: 25,
  heteroMaxTasksPerDs: 4,
  labelMode: 'smart', // 'smart' | 'all' | 'none'
  dark: false,
  enabledEdges: new Set(['SNAPSHOT_OF', 'SUBSET_OF', 'VERSION_OF', 'DERIVED_FROM', 'SIMILAR_TASK', 'HAS_TASK', 'IN_DOC']),
  enabledGrans: new Set(['base', 'anchor', 'subset', 'snapshot', 'version', 'derived']),
  nodes: [],
  edges: [],
  nodeById: new Map(),
  selectedNodeId: null,
  selectedEdge: null,
  hoverNodeId: null,
  hoverEdge: null,
  cam: { x: 0, y: 0, scale: 1 },
  simAlpha: 0,
  dragNode: null,
  isPanning: false,
  lastMouse: { x: 0, y: 0 },
};

// Render KPI cards
function initUI() {
  const m = GRAPH_DATA.meta;
  document.getElementById('kpiGrid').innerHTML = `
    <div class="kpi"><div class="kpi-val">${m.final_datasets}</div><div class="kpi-lbl">规范数据集节点</div></div>
    <div class="kpi"><div class="kpi-val">${m.final_relations}</div><div class="kpi-lbl">有向血缘关系边</div></div>
    <div class="kpi"><div class="kpi-val">${m.final_mentions}</div><div class="kpi-lbl">任务节点 (Task)</div></div>
    <div class="kpi"><div class="kpi-val">${m.task_sim_edges}</div><div class="kpi-lbl">相似任务桥边</div></div>
  `;

  // Edge filters
  const ef = document.getElementById('edgeFilters');
  ef.innerHTML = ['SNAPSHOT_OF', 'SUBSET_OF', 'VERSION_OF', 'DERIVED_FROM', 'SIMILAR_TASK'].map(t => {
    const cnt = t === 'SIMILAR_TASK' ? GRAPH_DATA.sim_edges.length : (GRAPH_DATA.rel_counts[t] || 0);
    return `<div class="check-row">
      <label><input type="checkbox" checked data-edge="${t}" />
      <span class="line-swatch" style="background:${EDGE_COLORS[t].color}"></span>
      <span>${t}</span></label>
      <span class="pill">${cnt}</span>
    </div>`;
  }).join('');
  ef.querySelectorAll('input').forEach(inp => {
    inp.addEventListener('change', () => {
      if (inp.checked) state.enabledEdges.add(inp.dataset.edge);
      else state.enabledEdges.delete(inp.dataset.edge);
      rebuildGraph();
    });
  });

  // Gran filters
  const gf = document.getElementById('granFilters');
  gf.innerHTML = ['base', 'anchor', 'subset', 'snapshot', 'version', 'derived'].map(g => {
    const cnt = GRAPH_DATA.gran_counts[g] || 0;
    return `<div class="check-row">
      <label><input type="checkbox" checked data-gran="${g}" />
      <span class="dot" style="background:${GRAN_COLORS[g].color}"></span>
      <span>${GRAN_COLORS[g].label}</span></label>
      <span class="pill">${cnt}</span>
    </div>`;
  }).join('');
  gf.querySelectorAll('input').forEach(inp => {
    inp.addEventListener('change', () => {
      if (inp.checked) state.enabledGrans.add(inp.dataset.gran);
      else state.enabledGrans.delete(inp.dataset.gran);
      rebuildGraph();
    });
  });

  // Family chips
  renderFamilyChips();

  // Mode tabs
  document.querySelectorAll('.mode-tab').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.mode-tab').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.mode = btn.dataset.mode;
      renderModeControls();
      rebuildGraph();
    });
  });

  // Header buttons
  document.getElementById('btnToggleLabels').addEventListener('click', e => {
    state.labelMode = state.labelMode === 'smart' ? 'all' : (state.labelMode === 'all' ? 'none' : 'smart');
    e.target.textContent = '标签: ' + (state.labelMode === 'smart' ? '智能' : (state.labelMode === 'all' ? '全部' : '隐藏'));
    draw();
  });
  document.getElementById('btnTheme').addEventListener('click', e => {
    state.dark = !state.dark;
    document.body.classList.toggle('dark', state.dark);
    e.target.textContent = state.dark ? '浅色学术风' : '深色模式';
    draw();
  });
  document.getElementById('btnExportPng').addEventListener('click', () => {
    const link = document.createElement('a');
    link.download = `h_apt_kats_${state.mode}.png`;
    link.href = canvas.toDataURL('image/png');
    link.click();
  });
  document.getElementById('btnZoomIn').addEventListener('click', () => zoomBy(1.25));
  document.getElementById('btnZoomOut').addEventListener('click', () => zoomBy(0.8));
  document.getElementById('btnFit').addEventListener('click', () => fitCamera());
  document.getElementById('btnReLayout').addEventListener('click', () => rebuildGraph());

  // Search
  const sInp = document.getElementById('searchInput');
  const sRes = document.getElementById('searchResults');
  sInp.addEventListener('input', () => {
    const q = sInp.value.trim().toLowerCase();
    if (!q) { sRes.style.display = 'none'; return; }
    const hits = GRAPH_DATA.datasets.filter(d =>
      d.title.toLowerCase().includes(q) ||
      d.family.toLowerCase().includes(q) ||
      d.aliases.some(a => a.toLowerCase().includes(q))
    ).sort((a, b) => b.doc_count - a.doc_count).slice(0, 18);
    if (!hits.length) {
      sRes.innerHTML = `<div class="search-item" style="color:var(--muted)">无匹配数据集</div>`;
    } else {
      sRes.innerHTML = hits.map(d => `
        <div class="search-item" data-id="${d.id}">
          <div style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
            <span class="dot" style="background:${GRAN_COLORS[d.gran].color};margin-right:6px;"></span>
            <strong>${esc(d.title)}</strong>
          </div>
          <span class="pill">${d.doc_count}篇</span>
        </div>
      `).join('');
      sRes.querySelectorAll('.search-item[data-id]').forEach(el => {
        el.addEventListener('click', () => {
          sRes.style.display = 'none';
          sInp.value = dsById.get(el.dataset.id).title;
          focusDataset(el.dataset.id);
        });
      });
    }
    sRes.style.display = 'block';
  });
  document.addEventListener('click', e => {
    if (!e.target.closest('.search-wrap')) sRes.style.display = 'none';
  });

  renderModeControls();
  renderLegend();
}

function renderFamilyChips() {
  const wrap = document.getElementById('famChips');
  const topFams = GRAPH_DATA.families.filter(f => f.rel_count > 0 || f.count >= 2).slice(0, 26);
  wrap.innerHTML = topFams.map(f => `
    <span class="fam-chip ${state.mode === 'family' && state.selectedFamily === f.family ? 'active' : ''}" data-fam="${esc(f.family)}">
      ${esc(f.family)} (${f.count})
    </span>
  `).join('');
  wrap.querySelectorAll('.fam-chip').forEach(ch => {
    ch.addEventListener('click', () => {
      state.selectedFamily = ch.dataset.fam;
      state.mode = 'family';
      document.querySelectorAll('.mode-tab').forEach(b => b.classList.toggle('active', b.dataset.mode === 'family'));
      renderModeControls();
      renderFamilyChips();
      rebuildGraph();
    });
  });
}

function renderModeControls() {
  const box = document.getElementById('modeControls');
  if (state.mode === 'lineage') {
    box.innerHTML = `
      <div class="sec-title">全景视图设置</div>
      <div class="check-list">
        <div class="check-row">
          <label><input type="checkbox" id="chkOnlyRel" ${state.onlyLineageConnected ? 'checked' : ''} /> 仅显示含血缘关系的数据集家族</label>
        </div>
        <div class="range-row">
          <span style="font-size:12px;color:var(--muted)">最小论文数:</span>
          <input type="range" id="rngMinDoc" min="1" max="15" value="${state.minDocCount}" />
          <span class="pill" id="lblMinDoc">${state.minDocCount}</span>
        </div>
      </div>
    `;
    document.getElementById('chkOnlyRel').addEventListener('change', e => {
      state.onlyLineageConnected = e.target.checked;
      rebuildGraph();
    });
    document.getElementById('rngMinDoc').addEventListener('input', e => {
      state.minDocCount = parseInt(e.target.value, 10);
      document.getElementById('lblMinDoc').textContent = state.minDocCount;
      rebuildGraph();
    });
  } else if (state.mode === 'family') {
    const opts = GRAPH_DATA.families.slice(0, 80).map(f =>
      `<option value="${esc(f.family)}" ${f.family === state.selectedFamily ? 'selected' : ''}>${esc(f.family)} (${f.count}实体, ${f.total_docs}篇次)</option>`
    ).join('');
    box.innerHTML = `
      <div class="sec-title">单家族深潜设置</div>
      <select class="control-select" id="selFamily">${opts}</select>
      <div class="check-list" style="margin-top:8px;">
        <div class="check-row"><label><input type="checkbox" id="chkFamTasks" ${state.expandTasksInFamily ? 'checked' : ''} /> 展开关联任务节点 (Task)</label></div>
        <div class="check-row"><label><input type="checkbox" id="chkFamSim" ${state.expandSimBridgeInFamily ? 'checked' : ''} /> 展开跨数据集 SIMILAR_TASK 桥梁</label></div>
        <div class="check-row"><label><input type="checkbox" id="chkFamDocs" ${state.expandDocsInFamily ? 'checked' : ''} /> 展开论文节点 (Document)</label></div>
      </div>
    `;
    document.getElementById('selFamily').addEventListener('change', e => {
      state.selectedFamily = e.target.value;
      renderFamilyChips();
      rebuildGraph();
    });
    document.getElementById('chkFamTasks').addEventListener('change', e => { state.expandTasksInFamily = e.target.checked; rebuildGraph(); });
    document.getElementById('chkFamSim').addEventListener('change', e => { state.expandSimBridgeInFamily = e.target.checked; rebuildGraph(); });
    document.getElementById('chkFamDocs').addEventListener('change', e => { state.expandDocsInFamily = e.target.checked; rebuildGraph(); });
  } else {
    box.innerHTML = `
      <div class="sec-title">三层异构图子图设置</div>
      <div class="check-list">
        <div class="range-row">
          <span style="font-size:12px;color:var(--muted)">核心数据集 Top-N:</span>
          <input type="range" id="rngTopN" min="8" max="60" value="${state.heteroTopN}" />
          <span class="pill" id="lblTopN">${state.heteroTopN}</span>
        </div>
        <div class="range-row">
          <span style="font-size:12px;color:var(--muted)">每库展示任务上限:</span>
          <input type="range" id="rngMaxT" min="1" max="8" value="${state.heteroMaxTasksPerDs}" />
          <span class="pill" id="lblMaxT">${state.heteroMaxTasksPerDs}</span>
        </div>
      </div>
    `;
    document.getElementById('rngTopN').addEventListener('input', e => {
      state.heteroTopN = parseInt(e.target.value, 10);
      document.getElementById('lblTopN').textContent = state.heteroTopN;
      rebuildGraph();
    });
    document.getElementById('rngMaxT').addEventListener('input', e => {
      state.heteroMaxTasksPerDs = parseInt(e.target.value, 10);
      document.getElementById('lblMaxT').textContent = state.heteroMaxTasksPerDs;
      rebuildGraph();
    });
  }
}

function renderLegend() {
  const leg = document.getElementById('canvasLegend');
  const items = [
    ['base', 'dot'], ['anchor', 'dot'], ['subset', 'dot'], ['snapshot', 'dot'], ['version', 'dot'], ['derived', 'dot'], ['task', 'dot'],
    ['SNAPSHOT_OF', 'line'], ['SUBSET_OF', 'line'], ['VERSION_OF', 'line'], ['DERIVED_FROM', 'line'], ['SIMILAR_TASK', 'line']
  ];
  leg.innerHTML = items.map(([k, kind]) => {
    if (kind === 'dot') {
      return `<span class="legend-item"><span class="dot" style="background:${GRAN_COLORS[k].color}"></span>${GRAN_COLORS[k].label.split(' ')[0]}</span>`;
    }
    return `<span class="legend-item"><span class="line-swatch" style="background:${EDGE_COLORS[k].color}"></span>${k}</span>`;
  }).join('');
}

// Build nodes & edges for current mode
function rebuildGraph() {
  const nodes = [];
  const edges = [];
  const addedNodes = new Set();

  function addDatasetNode(d, extra = {}) {
    if (addedNodes.has(d.id)) return;
    addedNodes.add(d.id);
    const radius = d.anchor ? 15 : Math.min(28, 6.5 + Math.log1p(d.doc_count) * 4.3);
    nodes.push({
      id: d.id,
      kind: 'dataset',
      gran: d.gran,
      label: d.title,
      family: d.family,
      doc_count: d.doc_count,
      is_seed: d.is_seed,
      r: radius,
      color: GRAN_COLORS[d.gran].color,
      data: d,
      x: (Math.random() - 0.5) * 600,
      y: (Math.random() - 0.5) * 600,
      vx: 0, vy: 0,
      ...extra,
    });
  }

  function addTaskNode(m, extra = {}) {
    if (addedNodes.has(m.id)) return;
    addedNodes.add(m.id);
    nodes.push({
      id: m.id,
      kind: 'task',
      gran: 'task',
      label: `[${m.role}] ${m.task.slice(0, 36)}...`,
      r: 5.5,
      color: GRAN_COLORS.task.color,
      data: m,
      x: (Math.random() - 0.5) * 500,
      y: (Math.random() - 0.5) * 500,
      vx: 0, vy: 0,
      ...extra,
    });
  }

  function addDocNode(paperId, extra = {}) {
    const id = 'doc::' + paperId;
    if (addedNodes.has(id)) return;
    addedNodes.add(id);
    nodes.push({
      id,
      kind: 'doc',
      gran: 'doc',
      label: paperId.slice(0, 28) + (paperId.length > 28 ? '…' : ''),
      r: 4.5,
      color: GRAN_COLORS.doc.color,
      data: { paper: paperId },
      x: (Math.random() - 0.5) * 500,
      y: (Math.random() - 0.5) * 500,
      vx: 0, vy: 0,
      ...extra,
    });
  }

  if (state.mode === 'lineage') {
    for (const d of GRAPH_DATA.datasets) {
      if (!state.enabledGrans.has(d.gran)) continue;
      if (state.onlyLineageConnected && !relNodeSet.has(d.id)) continue;
      if (!d.anchor && d.doc_count < state.minDocCount) continue;
      addDatasetNode(d);
    }
    for (const r of GRAPH_DATA.relations) {
      if (!state.enabledEdges.has(r.type)) continue;
      if (addedNodes.has(r.src) && addedNodes.has(r.dst)) {
        edges.push({ src: r.src, dst: r.dst, type: r.type, directed: true, color: EDGE_COLORS[r.type].color, data: r });
      }
    }
    // Cluster initial positions by family so layout converges super cleanly!
    const famMap = new Map();
    for (const n of nodes) {
      if (!famMap.has(n.family)) famMap.set(n.family, []);
      famMap.get(n.family).push(n);
    }
    const famKeys = Array.from(famMap.keys()).sort((a, b) => famMap.get(b).length - famMap.get(a).length);
    const cols = Math.ceil(Math.sqrt(famKeys.length));
    famKeys.forEach((fk, idx) => {
      const members = famMap.get(fk);
      const gx = ((idx % cols) - cols / 2) * 240;
      const gy = (Math.floor(idx / cols) - Math.ceil(famKeys.length / cols) / 2) * 240;
      members.sort((a, b) => (b.gran === 'base' || b.gran === 'anchor' ? 1 : 0) - (a.gran === 'base' || a.gran === 'anchor' ? 1 : 0) || b.doc_count - a.doc_count);
      members.forEach((n, j) => {
        if (j === 0) { n.x = gx; n.y = gy; }
        else {
          const ang = (j / Math.max(1, members.length - 1)) * Math.PI * 2;
          const rad = 45 + Math.min(90, members.length * 2.5);
          n.x = gx + Math.cos(ang) * rad;
          n.y = gy + Math.sin(ang) * rad;
        }
      });
    });
  } else if (state.mode === 'family') {
    const fam = state.selectedFamily;
    const coreIds = new Set();
    for (const d of GRAPH_DATA.datasets) {
      if (d.family === fam) coreIds.add(d.id);
    }
    // Include 1-hop lineage parents/children even if family string differs slightly
    for (const r of GRAPH_DATA.relations) {
      if (coreIds.has(r.src) || coreIds.has(r.dst)) {
        coreIds.add(r.src);
        coreIds.add(r.dst);
      }
    }
    const coreList = Array.from(coreIds).map(id => dsById.get(id)).filter(Boolean);
    coreList.sort((a, b) => (b.anchor || b.gran === 'base' ? 1 : 0) - (a.anchor || a.gran === 'base' ? 1 : 0) || b.doc_count - a.doc_count);
    coreList.forEach((d, i) => {
      if (!state.enabledGrans.has(d.gran)) return;
      if (i === 0) addDatasetNode(d, { x: 0, y: 0 });
      else {
        const ang = ((i - 1) / Math.max(1, coreList.length - 1)) * Math.PI * 2;
        const rad = 160 + (i % 2) * 50;
        addDatasetNode(d, { x: Math.cos(ang) * rad, y: Math.sin(ang) * rad });
      }
    });
    for (const r of GRAPH_DATA.relations) {
      if (!state.enabledEdges.has(r.type)) continue;
      if (addedNodes.has(r.src) && addedNodes.has(r.dst)) {
        edges.push({ src: r.src, dst: r.dst, type: r.type, directed: true, color: EDGE_COLORS[r.type].color, data: r });
      }
    }
    if (state.expandTasksInFamily) {
      const famTaskIds = new Set();
      for (const d of coreList) {
        if (!addedNodes.has(d.id)) continue;
        const pNode = nodes.find(n => n.id === d.id);
        const ms = (mentionsByDs.get(d.id) || []).slice(0, 6);
        ms.forEach((m, k) => {
          const ang = (k / Math.max(1, ms.length)) * Math.PI * 2 + Math.random() * 0.4;
          addTaskNode(m, { x: pNode.x + Math.cos(ang) * 70, y: pNode.y + Math.sin(ang) * 70 });
          famTaskIds.add(m.id);
          edges.push({ src: d.id, dst: m.id, type: 'HAS_TASK', directed: false, color: EDGE_COLORS.HAS_TASK.color, data: { type: 'HAS_TASK' } });
          if (state.expandDocsInFamily) {
            addDocNode(m.paper, { x: pNode.x + Math.cos(ang) * 115, y: pNode.y + Math.sin(ang) * 115 });
            edges.push({ src: m.id, dst: 'doc::' + m.paper, type: 'IN_DOC', directed: false, color: EDGE_COLORS.IN_DOC.color, data: { type: 'IN_DOC' } });
          }
        });
      }
      if (state.expandSimBridgeInFamily && state.enabledEdges.has('SIMILAR_TASK')) {
        let bridges = 0;
        for (const tid of famTaskIds) {
          const nbrs = (simAdj.get(tid) || []).slice(0, 3);
          for (const nb of nbrs) {
            if (bridges > 45) break;
            const otherM = mentionById.get(nb.other);
            if (!otherM) continue;
            if (!addedNodes.has(otherM.id)) {
              const otherDs = dsById.get(otherM.ds);
              if (otherDs && !addedNodes.has(otherDs.id)) {
                const ang = Math.random() * Math.PI * 2;
                addDatasetNode(otherDs, { x: Math.cos(ang) * 340, y: Math.sin(ang) * 340 });
              }
              const oNode = nodes.find(n => n.id === otherM.ds);
              addTaskNode(otherM, { x: (oNode ? oNode.x : 0) + (Math.random()-0.5)*60, y: (oNode ? oNode.y : 0) + (Math.random()-0.5)*60 });
              if (oNode) {
                edges.push({ src: otherM.ds, dst: otherM.id, type: 'HAS_TASK', directed: false, color: EDGE_COLORS.HAS_TASK.color, data: { type: 'HAS_TASK' } });
              }
            }
            edges.push({ src: tid, dst: otherM.id, type: 'SIMILAR_TASK', directed: false, color: EDGE_COLORS.SIMILAR_TASK.color, data: { type: 'SIMILAR_TASK', w: nb.w } });
            bridges++;
          }
        }
      }
    }
  } else {
    // Mode 3: Full 3-layer hetero subgraph around Top-N datasets
    const topDs = [...GRAPH_DATA.datasets]
      .filter(d => state.enabledGrans.has(d.gran))
      .sort((a, b) => b.doc_count - a.doc_count)
      .slice(0, state.heteroTopN);
    topDs.forEach((d, i) => {
      const ang = (i / Math.max(1, topDs.length)) * Math.PI * 2;
      const rad = 220 + (i % 3) * 80;
      addDatasetNode(d, { x: Math.cos(ang) * rad, y: Math.sin(ang) * rad });
    });
    for (const r of GRAPH_DATA.relations) {
      if (!state.enabledEdges.has(r.type)) continue;
      if (addedNodes.has(r.src) && addedNodes.has(r.dst)) {
        edges.push({ src: r.src, dst: r.dst, type: r.type, directed: true, color: EDGE_COLORS[r.type].color, data: r });
      }
    }
    const keptTasks = new Set();
    for (const d of topDs) {
      const pNode = nodes.find(n => n.id === d.id);
      const ms = (mentionsByDs.get(d.id) || []).slice(0, state.heteroMaxTasksPerDs);
      ms.forEach((m, k) => {
        const ang = (k / Math.max(1, ms.length)) * Math.PI * 2;
        addTaskNode(m, { x: pNode.x + Math.cos(ang) * 55, y: pNode.y + Math.sin(ang) * 55 });
        keptTasks.add(m.id);
        edges.push({ src: d.id, dst: m.id, type: 'HAS_TASK', directed: false, color: EDGE_COLORS.HAS_TASK.color, data: { type: 'HAS_TASK' } });
      });
    }
    if (state.enabledEdges.has('SIMILAR_TASK')) {
      for (const e of GRAPH_DATA.sim_edges) {
        if (keptTasks.has(e.u) && keptTasks.has(e.v)) {
          edges.push({ src: e.u, dst: e.v, type: 'SIMILAR_TASK', directed: false, color: EDGE_COLORS.SIMILAR_TASK.color, data: { type: 'SIMILAR_TASK', w: e.w } });
        }
      }
    }
  }

  state.nodes = nodes;
  state.edges = edges;
  state.nodeById = new Map(nodes.map(n => [n.id, n]));
  state.simAlpha = 1.0;

  // Run fast warm-up iterations before first paint
  for (let i = 0; i < 65; i++) stepSimulation(0.85);
  fitCamera();
  updateStatsHud();
  draw();
}

function updateStatsHud() {
  const nDs = state.nodes.filter(n => n.kind === 'dataset').length;
  const nTask = state.nodes.filter(n => n.kind === 'task').length;
  const nDoc = state.nodes.filter(n => n.kind === 'doc').length;
  const nRel = state.edges.filter(e => e.directed).length;
  const nSim = state.edges.filter(e => e.type === 'SIMILAR_TASK').length;
  document.getElementById('viewStats').innerHTML =
    `当前视图：<strong>${nDs}</strong> 数据集 · <strong>${nRel}</strong> 血缘边` +
    (nTask ? ` · <strong>${nTask}</strong> 任务 · <strong>${nSim}</strong> 相似桥` : '') +
    (nDoc ? ` · <strong>${nDoc}</strong> 论文` : '');
}

// Force-directed simulation (smooth, fast)
function stepSimulation(cooling = 0.96) {
  if (state.simAlpha < 0.015) return;
  const nodes = state.nodes;
  const edges = state.edges;
  const n = nodes.length;
  if (!n) return;

  const repulse = state.mode === 'lineage' ? 1400 : 1100;
  const gravity = 0.014;

  // Pairwise repulsion (grid-capped for smooth FPS when n > 300)
  for (let i = 0; i < n; i++) {
    const a = nodes[i];
    // gentle center pull
    a.vx -= a.x * gravity * state.simAlpha;
    a.vy -= a.y * gravity * state.simAlpha;
    for (let j = i + 1; j < n; j++) {
      const b = nodes[j];
      let dx = a.x - b.x;
      let dy = a.y - b.y;
      let d2 = dx * dx + dy * dy + 0.1;
      if (d2 > 140000) continue;
      const minDist = a.r + b.r + 18;
      let f = (repulse / d2) * state.simAlpha;
      if (d2 < minDist * minDist) f *= 2.4;
      const dist = Math.sqrt(d2);
      const fx = (dx / dist) * f;
      const fy = (dy / dist) * f;
      a.vx += fx; a.vy += fy;
      b.vx -= fx; b.vy -= fy;
    }
  }

  // Spring attraction along edges
  for (const e of edges) {
    const a = state.nodeById.get(e.src);
    const b = state.nodeById.get(e.dst);
    if (!a || !b) continue;
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const dist = Math.sqrt(dx * dx + dy * dy) || 1;
    const target = e.type === 'HAS_TASK' ? 58 : (e.type === 'IN_DOC' ? 45 : (e.type === 'SIMILAR_TASK' ? 130 : 95));
    const k = e.type === 'SIMILAR_TASK' ? 0.012 : 0.055;
    const f = (dist - target) * k * state.simAlpha;
    const fx = (dx / dist) * f;
    const fy = (dy / dist) * f;
    a.vx += fx; a.vy += fy;
    b.vx -= fx; b.vy -= fy;
  }

  for (const nd of nodes) {
    if (state.dragNode === nd) { nd.vx = 0; nd.vy = 0; continue; }
    nd.vx *= 0.80;
    nd.vy *= 0.80;
    const maxV = 22;
    const v = Math.sqrt(nd.vx * nd.vx + nd.vy * nd.vy);
    if (v > maxV) { nd.vx = (nd.vx / v) * maxV; nd.vy = (nd.vy / v) * maxV; }
    nd.x += nd.vx;
    nd.y += nd.vy;
  }
  state.simAlpha *= cooling;
}

// Canvas setup & rendering
const canvas = document.getElementById('graphCanvas');
const ctx = canvas.getContext('2d');
function resizeCanvas() {
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}
window.addEventListener('resize', resizeCanvas);

function worldToScreen(wx, wy) {
  const rect = canvas.parentElement.getBoundingClientRect();
  return {
    x: (wx - state.cam.x) * state.cam.scale + rect.width / 2,
    y: (wy - state.cam.y) * state.cam.scale + rect.height / 2,
  };
}
function screenToWorld(sx, sy) {
  const rect = canvas.parentElement.getBoundingClientRect();
  return {
    x: (sx - rect.width / 2) / state.cam.scale + state.cam.x,
    y: (sy - rect.height / 2) / state.cam.scale + state.cam.y,
  };
}

function fitCamera() {
  if (!state.nodes.length) return;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const n of state.nodes) {
    if (n.x < minX) minX = n.x;
    if (n.x > maxX) maxX = n.x;
    if (n.y < minY) minY = n.y;
    if (n.y > maxY) maxY = n.y;
  }
  const rect = canvas.parentElement.getBoundingClientRect();
  const w = Math.max(120, maxX - minX + 140);
  const h = Math.max(120, maxY - minY + 140);
  state.cam.x = (minX + maxX) / 2;
  state.cam.y = (minY + maxY) / 2;
  state.cam.scale = Math.min(1.6, Math.max(0.18, Math.min(rect.width / w, rect.height / h) * 0.90));
  draw();
}

function zoomBy(factor, cx, cy) {
  const rect = canvas.parentElement.getBoundingClientRect();
  const sx = cx ?? rect.width / 2;
  const sy = cy ?? rect.height / 2;
  const before = screenToWorld(sx, sy);
  state.cam.scale = Math.min(4.5, Math.max(0.12, state.cam.scale * factor));
  const after = screenToWorld(sx, sy);
  state.cam.x += before.x - after.x;
  state.cam.y += before.y - after.y;
  draw();
}

function draw() {
  const rect = canvas.parentElement.getBoundingClientRect();
  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);

  // Highlighted neighborhood
  const focusId = state.hoverNodeId || state.selectedNodeId;
  const nbrSet = new Set();
  if (focusId) {
    nbrSet.add(focusId);
    for (const e of state.edges) {
      if (e.src === focusId) nbrSet.add(e.dst);
      if (e.dst === focusId) nbrSet.add(e.src);
    }
  }

  ctx.save();
  ctx.translate(W / 2, H / 2);
  ctx.scale(state.cam.scale, state.cam.scale);
  ctx.translate(-state.cam.x, -state.cam.y);

  // Draw edges
  for (const e of state.edges) {
    const a = state.nodeById.get(e.src);
    const b = state.nodeById.get(e.dst);
    if (!a || !b) continue;
    const isHL = focusId && (e.src === focusId || e.dst === focusId);
    const isSel = state.selectedEdge === e || state.hoverEdge === e;
    const dimmed = focusId && !isHL && !isSel;

    ctx.save();
    ctx.globalAlpha = dimmed ? 0.12 : (isHL || isSel ? 0.95 : (e.type === 'HAS_TASK' || e.type === 'IN_DOC' ? 0.35 : 0.72));
    ctx.strokeStyle = e.color;
    ctx.lineWidth = (isHL || isSel ? 2.6 : (e.directed ? 1.7 : 1.0)) / Math.sqrt(Math.max(0.5, state.cam.scale));
    if (e.type === 'SIMILAR_TASK') ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();

    // Directed arrow for lineage edges (child -> parent)
    if (e.directed) {
      const ang = Math.atan2(b.y - a.y, b.x - a.x);
      const dist = Math.hypot(b.x - a.x, b.y - a.y);
      if (dist > b.r + 8) {
        const ax = b.x - Math.cos(ang) * (b.r + 3);
        const ay = b.y - Math.sin(ang) * (b.r + 3);
        const head = isHL || isSel ? 8.5 : 6.5;
        ctx.fillStyle = e.color;
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(ax - head * Math.cos(ang - 0.42), ay - head * Math.sin(ang - 0.42));
        ctx.lineTo(ax - head * Math.cos(ang + 0.42), ay - head * Math.sin(ang + 0.42));
        ctx.closePath();
        ctx.fill();
      }
    }
    ctx.restore();
  }

  // Draw nodes
  for (const n of state.nodes) {
    const isFocus = n.id === state.selectedNodeId || n.id === state.hoverNodeId;
    const dimmed = focusId && !nbrSet.has(n.id);

    ctx.save();
    ctx.globalAlpha = dimmed ? 0.18 : 1.0;

    if (isFocus) {
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r + 5, 0, Math.PI * 2);
      ctx.fillStyle = state.dark ? 'rgba(96,165,250,0.32)' : 'rgba(37,99,235,0.22)';
      ctx.fill();
    }

    ctx.beginPath();
    if (n.kind === 'task') {
      // Diamond for Task node
      ctx.moveTo(n.x, n.y - n.r);
      ctx.lineTo(n.x + n.r, n.y);
      ctx.lineTo(n.x, n.y + n.r);
      ctx.lineTo(n.x - n.r, n.y);
      ctx.closePath();
    } else if (n.kind === 'doc') {
      // Square for Document node
      ctx.rect(n.x - n.r, n.y - n.r, n.r * 2, n.r * 2);
    } else {
      ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
    }
    ctx.fillStyle = n.color;
    ctx.fill();
    ctx.lineWidth = isFocus ? 2.4 : (n.is_seed ? 2.0 : 1.2);
    ctx.strokeStyle = isFocus ? '#facc15' : (n.is_seed ? '#0f172a' : (state.dark ? '#0f172a' : '#ffffff'));
    ctx.stroke();

    // Label visibility
    const showLbl =
      state.labelMode === 'all' ||
      (state.labelMode === 'smart' && (
        isFocus ||
        (focusId && nbrSet.has(n.id) && n.kind === 'dataset') ||
        (n.kind === 'dataset' && (n.doc_count >= 5 || n.gran === 'anchor' || (state.mode === 'family' && n.kind === 'dataset') || state.cam.scale > 1.05))
      ));
    if (showLbl && state.labelMode !== 'none') {
      const fsize = Math.max(9.5, Math.min(13.5, (n.kind === 'dataset' ? 11.5 : 9.5) / Math.pow(state.cam.scale, 0.25)));
      ctx.font = `${n.doc_count >= 10 || isFocus ? '700' : '500'} ${fsize}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      const txt = n.label.length > 34 ? n.label.slice(0, 32) + '…' : n.label;
      ctx.fillStyle = state.dark ? '#f1f5f9' : '#0f172a';
      ctx.fillText(txt, n.x, n.y + n.r + 3);
    }
    ctx.restore();
  }
  ctx.restore();
}

// Hit testing
function findNodeAt(sx, sy) {
  const w = screenToWorld(sx, sy);
  for (let i = state.nodes.length - 1; i >= 0; i--) {
    const n = state.nodes[i];
    const hitR = Math.max(n.r + 4, 9 / state.cam.scale);
    if (Math.hypot(n.x - w.x, n.y - w.y) <= hitR) return n;
  }
  return null;
}

function findEdgeAt(sx, sy) {
  const w = screenToWorld(sx, sy);
  const tol = 6 / state.cam.scale;
  for (const e of state.edges) {
    const a = state.nodeById.get(e.src);
    const b = state.nodeById.get(e.dst);
    if (!a || !b) continue;
    const dx = b.x - a.x, dy = b.y - a.y;
    const len2 = dx * dx + dy * dy;
    if (len2 < 1) continue;
    let t = ((w.x - a.x) * dx + (w.y - a.y) * dy) / len2;
    if (t < 0.05 || t > 0.95) continue;
    const px = a.x + t * dx, py = a.y + t * dy;
    if (Math.hypot(w.x - px, w.y - py) <= tol) return e;
  }
  return null;
}

// Mouse interactions
const tooltip = document.getElementById('tooltip');
canvas.addEventListener('mousedown', e => {
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
  state.lastMouse = { x: sx, y: sy };
  const hit = findNodeAt(sx, sy);
  if (hit) {
    state.dragNode = hit;
    state.selectedNodeId = hit.id;
    state.selectedEdge = null;
    renderInspectorNode(hit);
    draw();
  } else {
    const hitE = findEdgeAt(sx, sy);
    if (hitE) {
      state.selectedEdge = hitE;
      state.selectedNodeId = null;
      renderInspectorEdge(hitE);
      draw();
    } else {
      state.isPanning = true;
      canvas.classList.add('dragging');
    }
  }
});

canvas.addEventListener('mousemove', e => {
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
  if (state.dragNode) {
    const w = screenToWorld(sx, sy);
    state.dragNode.x = w.x;
    state.dragNode.y = w.y;
    state.simAlpha = Math.max(state.simAlpha, 0.25);
    draw();
    return;
  }
  if (state.isPanning) {
    state.cam.x -= (sx - state.lastMouse.x) / state.cam.scale;
    state.cam.y -= (sy - state.lastMouse.y) / state.cam.scale;
    state.lastMouse = { x: sx, y: sy };
    draw();
    return;
  }
  const hit = findNodeAt(sx, sy);
  const hitE = hit ? null : findEdgeAt(sx, sy);
  state.hoverNodeId = hit ? hit.id : null;
  state.hoverEdge = hitE;
  canvas.style.cursor = hit || hitE ? 'pointer' : 'grab';

  if (hit) {
    tooltip.style.display = 'block';
    tooltip.style.left = Math.min(rect.width - 330, sx + 14) + 'px';
    tooltip.style.top = Math.min(rect.height - 120, sy + 14) + 'px';
    if (hit.kind === 'dataset') {
      const d = hit.data;
      tooltip.innerHTML = `<strong>${esc(d.title)}</strong><br/>家族：${esc(d.family)} · 粒度：${d.tags.join(', ')}<br/>论文频次：${d.doc_count} 篇${d.is_seed ? ' · 种子基座' : ''}`;
    } else if (hit.kind === 'task') {
      const m = hit.data;
      tooltip.innerHTML = `<strong>Task (${esc(m.role)})</strong><br/>所属库：${esc(dsById.get(m.ds)?.title || m.ds)}<br/>${esc(m.task.slice(0, 140))}…`;
    } else {
      tooltip.innerHTML = `<strong>论文</strong><br/>${esc(hit.data.paper)}`;
    }
  } else if (hitE) {
    tooltip.style.display = 'block';
    tooltip.style.left = Math.min(rect.width - 330, sx + 14) + 'px';
    tooltip.style.top = Math.min(rect.height - 120, sy + 14) + 'px';
    const a = state.nodeById.get(hitE.src), b = state.nodeById.get(hitE.dst);
    tooltip.innerHTML = `<strong>${hitE.type}</strong><br/>${esc(a?.label || hitE.src)} → ${esc(b?.label || hitE.dst)}` +
      (hitE.data?.note ? `<br/><span style="color:#cbd5e1">${esc(hitE.data.note.slice(0, 150))}</span>` : '') +
      (hitE.data?.w ? `<br/>相似度权重：${hitE.data.w}` : '');
  } else {
    tooltip.style.display = 'none';
  }
  draw();
});

window.addEventListener('mouseup', () => {
  state.dragNode = null;
  state.isPanning = false;
  canvas.classList.remove('dragging');
});

canvas.addEventListener('wheel', e => {
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  zoomBy(e.deltaY < 0 ? 1.15 : 0.87, e.clientX - rect.left, e.clientY - rect.top);
}, { passive: false });

canvas.addEventListener('dblclick', e => {
  const rect = canvas.getBoundingClientRect();
  const hit = findNodeAt(e.clientX - rect.left, e.clientY - rect.top);
  if (hit && hit.kind === 'dataset') {
    state.selectedFamily = hit.data.family;
    state.mode = 'family';
    document.querySelectorAll('.mode-tab').forEach(b => b.classList.toggle('active', b.dataset.mode === 'family'));
    renderModeControls();
    renderFamilyChips();
    rebuildGraph();
    focusDataset(hit.id);
  }
});

// Focus dataset helper
function focusDataset(eid) {
  let nd = state.nodeById.get(eid);
  if (!nd) {
    const d = dsById.get(eid);
    if (!d) return;
    state.selectedFamily = d.family;
    state.mode = 'family';
    document.querySelectorAll('.mode-tab').forEach(b => b.classList.toggle('active', b.dataset.mode === 'family'));
    renderModeControls();
    renderFamilyChips();
    rebuildGraph();
    nd = state.nodeById.get(eid);
  }
  if (!nd) return;
  state.selectedNodeId = nd.id;
  state.selectedEdge = null;
  state.cam.x = nd.x;
  state.cam.y = nd.y;
  state.cam.scale = Math.max(state.cam.scale, 1.15);
  renderInspectorNode(nd);
  draw();
}

// Inspector Renderers
function renderInspectorNode(nd) {
  const panel = document.getElementById('inspector');
  if (nd.kind === 'dataset') {
    const d = nd.data;
    const parents = parentsByDs.get(d.id) || [];
    const children = childrenByDs.get(d.id) || [];
    const ms = mentionsByDs.get(d.id) || [];
    panel.innerHTML = `
      <div class="insp-card">
        <h3 class="insp-title">${esc(d.title)}</h3>
        <div class="badge-row">
          <span class="tag-badge" style="background:${GRAN_COLORS[d.gran].color}">${d.tags.join(' + ')}</span>
          <span class="pill">家族: ${esc(d.family)}</span>
          <span class="pill">${d.doc_count} 篇论文</span>
          ${d.is_seed ? '<span class="pill" style="color:var(--accent)">种子基座</span>' : ''}
          ${d.version ? `<span class="pill">v: ${esc(d.version)}</span>` : ''}
          ${d.subset ? `<span class="pill">sub: ${esc(d.subset)}</span>` : ''}
        </div>
        <div style="font-size:12px;line-height:1.5;color:var(--text);margin-bottom:8px;">${esc(d.desc || '无描述')}</div>
        ${d.aliases.length ? `<div style="font-size:11px;color:var(--muted)"><strong>别名：</strong>${d.aliases.map(esc).join(' · ')}</div>` : ''}
        <div style="margin-top:9px;display:flex;gap:6px;">
          <button class="btn btn-primary" onclick="diveFamily('${escJs(d.family)}','${d.id}')">深潜该家族 + 任务图</button>
        </div>
      </div>

      <div>
        <div class="sec-title">向上血缘 / 父源（${parents.length}）</div>
        ${parents.length ? parents.map(r => `
          <div class="rel-item" onclick="focusDataset('${r.dst}')">
            <div class="rel-head">
              <strong>→ ${esc(dsById.get(r.dst)?.title || r.dst)}</strong>
              <span class="tag-badge" style="background:${EDGE_COLORS[r.type].color}">${r.type}</span>
            </div>
            <div class="rel-note">${esc(r.note)}</div>
          </div>
        `).join('') : '<div style="font-size:12px;color:var(--muted)">顶层基座节点（无上级父源）</div>'}
      </div>

      <div>
        <div class="sec-title">向下血缘 / 子集与衍生（${children.length}）</div>
        ${children.length ? children.slice(0, 30).map(r => `
          <div class="rel-item" onclick="focusDataset('${r.src}')">
            <div class="rel-head">
              <strong>← ${esc(dsById.get(r.src)?.title || r.src)}</strong>
              <span class="tag-badge" style="background:${EDGE_COLORS[r.type].color}">${r.type}</span>
            </div>
            <div class="rel-note">${esc(r.note)}</div>
          </div>
        `).join('') : '<div style="font-size:12px;color:var(--muted)">叶节点（暂无下级子集/衍生）</div>'}
      </div>

      <div>
        <div class="sec-title">关联论文任务明细（共 ${ms.length} 条，展示前 15 条）</div>
        ${ms.slice(0, 15).map(m => `
          <div class="mention-item">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
              <span class="tag-badge" style="background:${ROLE_COLORS[m.role] || '#475569'}">${esc(m.role)}</span>
              <span style="font-size:10.5px;color:var(--muted)">${esc(m.id)}</span>
            </div>
            <div class="mention-paper" style="margin-top:4px;">${esc(m.paper)}</div>
            <div class="mention-task">${esc(m.task)}</div>
            ${m.quote ? `<div class="mention-quote">“${esc(m.quote)}”</div>` : ''}
          </div>
        `).join('')}
      </div>
    `;
  } else if (nd.kind === 'task') {
    const m = nd.data;
    const ds = dsById.get(m.ds);
    const nbrs = simAdj.get(m.id) || [];
    panel.innerHTML = `
      <div class="insp-card">
        <div class="badge-row">
          <span class="tag-badge" style="background:${GRAN_COLORS.task.color}">Task 节点</span>
          <span class="tag-badge" style="background:${ROLE_COLORS[m.role] || '#475569'}">${esc(m.role)}</span>
        </div>
        <div style="font-size:12px;margin-bottom:6px;"><strong>所属数据集：</strong>
          <a href="javascript:void(0)" style="color:var(--accent)" onclick="focusDataset('${m.ds}')">${esc(ds?.title || m.ds)}</a>
        </div>
        <div class="mention-paper">${esc(m.paper)}</div>
        <div class="mention-task" style="margin-top:8px;">${esc(m.task)}</div>
        ${m.kw.length ? `<div style="margin-top:8px;display:flex;flex-wrap:wrap;gap:4px;">${m.kw.map(k => `<span class="pill">${esc(k)}</span>`).join('')}</div>` : ''}
        ${m.quote ? `<div class="mention-quote">“${esc(m.quote)}”</div>` : ''}
      </div>
      <div>
        <div class="sec-title">SIMILAR_TASK 相似任务桥梁（${nbrs.length}）</div>
        ${nbrs.slice(0, 12).map(nb => {
          const om = mentionById.get(nb.other);
          const ods = om ? dsById.get(om.ds) : null;
          return `<div class="rel-item" onclick="focusDataset('${om?.ds || ''}')">
            <div class="rel-head">
              <strong>${esc(ods?.title || nb.other)}</strong>
              <span class="pill">sim=${nb.w}</span>
            </div>
            <div class="rel-note">${esc((om?.task || '').slice(0, 120))}…</div>
          </div>`;
        }).join('') || '<div style="font-size:12px;color:var(--muted)">无相似任务桥边</div>'}
      </div>
    `;
  } else {
    panel.innerHTML = `<div class="insp-card"><h3 class="insp-title">论文节点</h3><div style="word-break:break-word;">${esc(nd.data.paper)}</div></div>`;
  }
}

function renderInspectorEdge(e) {
  const a = state.nodeById.get(e.src);
  const b = state.nodeById.get(e.dst);
  document.getElementById('inspector').innerHTML = `
    <div class="insp-card">
      <div class="badge-row">
        <span class="tag-badge" style="background:${e.color}">${e.type}</span>
        ${e.directed ? `<span class="pill">上行权重 ${e.data.w_up} / 下行权重 ${e.data.w_down}</span>` : ''}
        ${e.data?.w ? `<span class="pill">余弦相似度 ${e.data.w}</span>` : ''}
      </div>
      <div style="font-size:13px;line-height:1.6;">
        <strong>源节点：</strong> ${esc(a?.label || e.src)}<br/>
        <strong>目标节点：</strong> ${esc(b?.label || e.dst)}
      </div>
      ${e.data?.note ? `<div style="margin-top:10px;font-size:12px;line-height:1.5;color:var(--text);"><strong>血缘判定依据：</strong><br/>${esc(e.data.note)}</div>` : ''}
    </div>
  `;
}

window.diveFamily = function(fam, eid) {
  state.selectedFamily = fam;
  state.mode = 'family';
  document.querySelectorAll('.mode-tab').forEach(b => b.classList.toggle('active', b.dataset.mode === 'family'));
  renderModeControls();
  renderFamilyChips();
  rebuildGraph();
  focusDataset(eid);
};
window.focusDataset = focusDataset;

function esc(s) {
  return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
function escJs(s) {
  return String(s ?? '').replace(/\\/g, '\\\\').replace(/'/g, "\\'");
}

// Animation loop
function tick() {
  if (state.simAlpha >= 0.015) {
    stepSimulation(0.95);
    draw();
  }
  requestAnimationFrame(tick);
}

initUI();
resizeCanvas();
rebuildGraph();
tick();
</script>
</body>
</html>
"""


def export_graph_viewer(kb_dir: Path, out_html: Path) -> Path:
    payload = build_graph_payload(kb_dir)
    json_blob = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__GRAPH_DATA_JSON__", json_blob)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    size_kb = out_html.stat().st_size / 1024
    print(
        f"Generated {out_html} ({size_kb:.1f} KB) | "
        f"datasets={len(payload['datasets'])}, relations={len(payload['relations'])}, "
        f"mentions={len(payload['mentions'])}, sim_edges={len(payload['sim_edges'])}"
    )
    return out_html


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb-dir", type=Path, default=Path("kb/train449"))
    ap.add_argument("--out-html", type=Path, default=None)
    args = ap.parse_args()
    out_html = args.out_html or (args.kb_dir / "graph_viewer.html")
    export_graph_viewer(args.kb_dir, out_html)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
