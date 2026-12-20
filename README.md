# MaterialsRAG

**MaterialsRAG** 是一个面向材料科学文献的**层次化规范知识库与先例论文实证驱动的数据集发现系统**（离线两阶段增量规范化抽取 + 在线 `DVA v2` 保守实证精修）。

无需任何硬编码全局热门枢纽、无需 PageRank 图游走、无需 Reranker 模型，即可在热门大库、混合多粒度与长尾专库推荐任务上实现全面提升。

---

## 核心架构

### 1. 离线阶段：两阶段增量规范化抽取与层次化建库

1. **论文清洗与高并发单轮结构化抽取（`offline/preprocess.py`, `offline/extractor.py`）**
   - `PyMuPDF` 抽取 + `NFKC` 连字修复 + 智能截断参考文献（同时保留尾部的 *Data Availability / Code Availability / Methods*）。
   - 单次结构化抽取每篇论文真实使用的数据集提及，同步产出多值粒度标签（`base / version / snapshot / subset / derived`）、使用角色（`train_eval / pretrain / benchmark_test / structure_source / new_curated`）、无名称泄露的任务特征描述与原文证据句。
2. **27 种子表驱动的三级增量实体解析与谱系挂接（`offline/registry.py`）**
   - 省去传统全局并查集暴力合并，按 `L0 规则护栏精确匹配 → L1 双视图向量+线索召回 → L2 五分类 LLM 判别` 增量维护规范注册表。
   - 显式保留父子/衍生有向谱系边（`SUBSET_OF / VERSION_OF / SNAPSHOT_OF / DERIVED_FROM`），避免把细粒度子集与基础大库混为一谈或分裂成孤立碎片。
3. **双层向量索引与可交互图谱固化（`kb/builder.py`, `kb/viewer.py`）**
   - 输出三张规范表（`datasets.json`、`dataset_relations.json`、`dataset_mentions.json`）、双层向量矩阵（数据集描述 `ds_vecs.npy` + 论文任务 `task_vecs.npy` + FAISS 索引）及零依赖交互式图谱网页 `graph_viewer.html`。

> 仓库内置基于 **449 篇纯净训练论文** 预构建好的知识库 [`kb/train449/`](kb/train449/)（850 个规范实体、1,299 条论文提及、321 条谱系边、416 篇有效论文），克隆后无需重新抽论文即可直接体验在线推荐与打开 `kb/train449/graph_viewer.html`。

---

### 2. 在线阶段：`DVA v2`（Draft–Verify–Augment via Precedent-Paper KG）

在线引擎 [`MaterialsRAGEngine`](src/materials_rag/online/engine.py) 采用极简三步流（**零静态全局枢纽**）：

0. **离线本体三层去噪分区（加载时自动完成）**
   - **社区复用库（`COMMUNITY_REUSED`，113 个）**：`doc_count >= 2`；
   - **外部公开基础库（`PUBLIC_BASE_BENCHMARK`，134 个）**：`doc_count == 1` 且纯 `base` 且非 `new_curated`；
   - **过滤层（602 个单篇私有/衍生切片）**：不直接进入展示卡片，仅作为谱系回卷源。
1. **Step 1 · 无偏闭卷初拟（Draft）**  
   零语料提示生成初始 Top-10，形成不受单篇私有噪声干扰的干净主干。
2. **Step 2 · 先例论文局部共现 + 谱系向上回卷 + 非破坏性初稿审计（0 LLM）**
   - 在论文级融合 `BM25` 与 `任务向量 max 相似度`（无参数 RRF）召回 **Top-15 最相似先例论文**；
   - 按排名与相似度做局部同行共识投票，并将单篇子集/快照/衍生切片沿离线谱系边向上回卷给父库，提炼 **Top-5 先例论文真实共用包** 与 **≤10 张去噪证据卡**；
   - 对初稿 10 个名称做多级规范对齐，标注 `VERIFIED`（仅展示正向同行佐证）或 `UNVERIFIED`（高亮暴露泛指门户与编造名称）。
3. **Step 3 · 证据驱动的保守精修（Conservative Augment）**  
   单次 LLM 调用（约 3k 输入 tokens/题）：守住已核验经典主干 → 替换 `UNVERIFIED` 幻觉与泛指门户 → 提拔先例高频共现的新兴库与多粒度子集 → 输出简洁规范的最终 Top-10。

---

## 评测表现（100 题材料科学基准，方案 A 热门度分层，`k = 10`）

| 系统 | 整体 `L1-mAP / L2-mAP / nDCG / L2-R` | Head-only (49) `L2-R / L2-mAP / nDCG` | Mixed (25) `L2-R / L2-mAP / nDCG` | Tail-only (26) `L2-R / L2-mAP / nDCG` | Non-Head (51) `L2-R / L2-mAP / nDCG` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `KATS (Searcher)` | `0.3605 / 0.2803 / 0.3617 / 0.4745` | `0.6259 / 0.3739 / 0.4544` | `0.3780 / 0.2201 / 0.3404` | `0.2821 / 0.1617 / 0.2076` | `0.3291 / 0.1903 / 0.2727` |
| `Naive RAG (k=15)` | `0.4649 / 0.3721 / 0.4542 / 0.5717` | `0.7993 / 0.5457 / 0.6143` | `0.3600 / 0.2133 / 0.3541` | `0.3462 / 0.1974 / 0.2488` | `0.3529 / 0.2052 / 0.3004` |
| `固定 Top-10 (Base)` | `0.5006 / 0.4275 / 0.5043 / 0.5203` | `0.8503 / 0.7480 / 0.8226` | `0.3547 / 0.2368 / 0.3850` | `0.0577 / 0.0069 / 0.0192` | `0.2033 / 0.1196 / 0.1985` |
| `qwen-plus`（纯闭卷） | `0.5376 / 0.4550 / 0.5494 / 0.6023` | `0.7874 / 0.6375 / 0.7289` | `0.3593 / 0.2507 / 0.3900` | `0.4872 / 0.3073 / 0.3645` | `0.4245 / 0.2795 / 0.3770` |
| **`MaterialsRAG (DVA v2)`** | **`0.5777 / 0.4846 / 0.5767 / 0.7105`** | **`0.8844 / 0.6756 / 0.7515`** | **`0.4887 / 0.3397 / 0.4649`** | **`0.5962`** `/ 0.2641 / 0.3549` | **`0.5435 / 0.3012 / 0.4088`** |

---

## 快速开始

### 1. 安装依赖与配置密钥

```bash
pip install -e .
# 或 pip install -r requirements.txt

cp .env.example .env
# 在 .env 中填入你的 QWEN_API_KEY（或任意 OpenAI 兼容接口密钥）
```

### 2. 直接基于内置知识库在线推荐（CLI）

```bash
# 单条科研任务查询
materials-rag query --kb-dir kb/train449 \
  "Training a universal machine-learning interatomic potential for solid-state electrolytes with DFT relaxation trajectories and formation energy benchmarks."

# 批量评测推理（输入为 [{"id": "...", "query": "..."}, ...]）
materials-rag query --kb-dir kb/train449 --batch-file queries.json --out-dir outputs/run1
```

### 3. 从你自己的论文 PDF 重新构建知识库（离线全流程）

```bash
# Step 1-2: 从 PDF 文件夹增量抽取三张规范表
materials-rag extract --pdf-dir path/to/pdfs --seed-file seeds/seed_datasets.json --out-dir outputs/extract

# Step 3: 清洗、向量化并构建分层知识图谱（附带生成交互式 HTML 图谱看板）
materials-rag build-kb --extract-dir outputs/extract --kb-dir outputs/my_kb --with-viewer

# 单独导出图谱可视化网页
materials-rag visualize --kb-dir kb/train449 --out-html kb/train449/graph_viewer.html
```

### 4. Python API 调用

见 [`examples/quickstart.py`](examples/quickstart.py)：

```python
from pathlib import Path
from materials_rag import MaterialsRAGConfig, MaterialsRAGEngine

config = MaterialsRAGConfig.from_env(Path(".env"))
engine = MaterialsRAGEngine(kb_dir=Path("kb/train449"), config=config)
res = engine.recommend("Inverse design of metal-organic frameworks for CO2 capture...")
print(res["datasets"])
```

---

## 项目结构

```text
MaterialsRAG/
├── pyproject.toml              # 打包配置与 CLI 入口 (materials-rag)
├── requirements.txt            # 核心依赖
├── .env.example                # API 环境变量模板（切勿提交 .env）
├── seeds/
│   ├── seed_datasets.json      # 27 个材料科学基础种子库
│   └── seed_datasets.csv
├── kb/
│   └── train449/               # 449 篇训练论文预构建分层知识库 + 交互式 graph_viewer.html
├── examples/
│   └── quickstart.py           # Python API 最小示例
└── src/materials_rag/
    ├── config.py               # 配置与 .env 加载
    ├── cli.py                  # 统一命令行接口
    ├── offline/
    │   ├── preprocess.py       # PDF 提取、NFKC 修复与参考文献智能截断
    │   ├── extractor.py        # 高并发单轮结构化提及抽取
    │   ├── registry.py         # 种子初始化的三级增量实体解析与谱系挂接
    │   └── pipeline.py         # 离线全量抽取流水线
    ├── kb/
    │   ├── builder.py          # 清洗、双层向量索引与有向加权分层图谱构建
    │   └── viewer.py           # 零依赖交互式 HTML5 Canvas 图谱可视化导出器
    └── online/
        ├── retrieval.py        # 本体三层去噪、先例论文 RRF 检索、谱系回卷与初稿审计
        └── engine.py           # MaterialsRAGEngine (DVA v2 在线推荐主引擎)
```
