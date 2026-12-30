# 本地课程知识库 RAG

本项目是一个面向课程 slides PDF 的 RAG 问答系统：PDF 清洗、规则切块、BM25 与 BGE+FAISS 向量检索；支持单路检索，也支持“BM25 + 向量多路召回 → RRF → BGE rerank”精排，再由 LLM 受约束生成并校验引用。当前默认主设置仍为 BM25+heading+top-5；多路召回与 rerank 是可切换的实验模式（仅支持 heading），尚未实现多格式解析与 OCR。

## 当前配置

- 语料：`Python scientific computing/slides` 下的 12 份 PDF，共 628 页，清洗后得到 555 个可索引内容页；
- 切块：固定长度 538 块（400 字符、60 字符重叠）和标题感知 555 块（每张内容幻灯片一块，带课程/幻灯片标题路径）；
- 向量模型：`BAAI/bge-small-zh-v1.5`，512 维，FAISS `IndexFlatIP`；
- 关键词基线：jieba + `rank_bm25.BM25Okapi`；
- 主问答设置：**BM25 + heading + top-5**；
- 多路召回 + rerank（可选，仅 heading）：BM25 与 BGE 各召回 top-20 → 按 `chunk_id` 去重 → RRF(k=60) → 最多 40 个候选 → BGE reranker 精排 → top-k；
- 重排模型：`BAAI/bge-reranker-base`（CrossEncoder，CPU）；首次使用需下载约 1.1GB 权重到 `.cache/huggingface`；
- 生成模型：OpenAI 兼容 API，在 `.env` 中配置。

## 快速开始

### 1. Python 环境

本项目使用 Python 3.12.10 和项目内 `.venv`。如在其他机器复现：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

复制 `.env.example` 为 `.env`，选择 API 时设置：

```dotenv
LLM_PROVIDER=openai
OPENAI_BASE_URL=你的OpenAI兼容地址
OPENAI_API_KEY=你的密钥
OPENAI_MODEL=模型名
```

不要把 `.env` 提交到版本库。

### 2. 数据、切块与索引

```powershell
$env:HF_HOME = (Join-Path $PWD ".cache\huggingface")

.\.venv\Scripts\python.exe scripts\check_env.py
.\.venv\Scripts\python.exe scripts\extract_slides.py
.\.venv\Scripts\python.exe scripts\chunk_slides.py
.\.venv\Scripts\python.exe scripts\audit_tokens.py
.\.venv\Scripts\python.exe scripts\build_index.py
```

`HF_HOME` 用于把 bge 模型缓存放在项目内。如果模型下载慢，可先设置 `$env:HF_ENDPOINT = "https://hf-mirror.com"`。

### 3. 运行评测与生成图表

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_retrieval.py
.\.venv\Scripts\python.exe scripts\evaluate_hybrid.py
.\.venv\Scripts\python.exe scripts\evaluate_qa.py
.\.venv\Scripts\python.exe scripts\evaluate_qa.py --method hybrid --strategy heading --k 5
.\.venv\Scripts\python.exe scripts\evaluate_qa.py --k 1
.\.venv\Scripts\python.exe scripts\evaluate_qa.py --k 3
.\.venv\Scripts\python.exe scripts\evaluate_qa.py --k 10
.\.venv\Scripts\python.exe scripts\make_report_figures.py
```

命令行问答：

```powershell
.\.venv\Scripts\python.exe scripts\ask.py "Python 语言在 1989 年末由谁开发？"
.\.venv\Scripts\python.exe scripts\ask.py "本课程如何用 Flask 部署 Web 应用？"
.\.venv\Scripts\python.exe scripts\ask.py "..." --method vector --strategy fixed --k 5
.\.venv\Scripts\python.exe scripts\ask.py "牛顿迭代法如何求根？" --method hybrid --strategy heading --k 5
```

### 4. 启动 Streamlit

```powershell
$env:USERPROFILE = "D:\Projects\RAG\.streamlit_home"
New-Item -ItemType Directory -Force -Path $env:USERPROFILE | Out-Null

.\.venv\Scripts\python.exe -m streamlit run app.py `
  --server.headless true `
  --browser.gatherUsageStats false
```

然后在浏览器打开 `http://localhost:8501`。本机系统用户目录不可写，所以用 `USERPROFILE` 把 Streamlit 配置目录指向项目内可写位置。该变量只对当前终端有效。

## 当前主要结果

30 道可回答题 + 10 道无答案题的检索评测：

| 检索器 | 切块 | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---:|---:|---:|---:|---:|
| BM25 | fixed | 0.6139 | 0.8556 | 0.8944 | 0.9278 | 0.8028 |
| BM25 | heading | 0.8333 | 0.8833 | 0.9500 | 0.9667 | 0.8983 |
| 向量 | fixed | 0.6000 | 0.7417 | 0.7861 | 0.8611 | 0.7537 |
| 向量 | heading | 0.5833 | 0.7167 | 0.7667 | 0.8167 | 0.6662 |

主设置下（BM25 + heading + top-5）：

- 30 道可回答题：29 道 `answered` 且逐条人工核对正确；Q13 因证据未检索到而拒答；
- 10 道无答案题：10/10 正确拒答；
- 最终回答的引用都能在检索上下文中找到支持；完整实验报告和图表保存在本地，不随代码仓库提交。

### 多路召回与 rerank（heading，30 题，67 条证据）

| 方案 | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| BM25 单路 top-10（当前主基线） | 0.8333 | 0.8833 | 0.9500 | 0.9667 | 0.8983 |
| BGE 向量单路 top-10 | 0.5833 | 0.7167 | 0.7667 | 0.8167 | 0.6662 |
| 多路各 top-20 → RRF（不 rerank） | 0.7000 | 0.8500 | 0.9167 | 0.9500 | 0.8125 |
| BM25 top-20 → rerank | 0.8167 | 0.9333 | **0.9833** | 1.0000 | **0.9028** |
| 向量 top-20 → rerank | 0.7167 | 0.7833 | 0.8333 | 0.8500 | 0.7778 |
| BM25 + 向量各 top-20 → RRF → rerank | 0.8167 | 0.9167 | 0.9667 | 1.0000 | 0.8944 |

多路召回的候选池覆盖全部 67 条标注证据（100%，平均 33.9 条候选），rerank 把 top-5 从 0.9500 提升到 0.9667，但 R@1/MRR 略低于 BM25 基线；在这 30 题上，**BM25 top-20 → rerank** 是更好的消融配置。向量路增加了候选多样性，但本评测中没有带来额外金标证据，还引入了噪声。因此当前默认仍保持 BM25；多路召回与 rerank 作为可切换实验分支保留，不据此宣称全面优于基线。完整消融指标见 `eval/results/hybrid_retrieval_metrics.csv` 与 `hybrid_retrieval_summary.json`。

## 目录结构

```text
app.py                     Streamlit 界面
scripts/                   解析、切块、建索引、评测、命令行问答、画图
src/rag/                   BM25、向量检索、多路召回与 rerank、受约束生成
data/raw/                  原始资料
data/processed/            页面记录与两套 chunks
data/index/                FAISS 索引、向量与 manifest
eval/                      30 题、10 道无答案题及评测结果
reports/                   本地实验报告与图表（不纳入 Git）
docs/                      审计与探索记录
```

## 仓库内容说明

仓库只推送代码、评测题目和必要的汇总结果，不包含：

- `data/raw/` 中的课程原始 PDF/PPT；
- 可由脚本重建的 `data/processed/` 与 `data/index/`；
- `reports/` 中的完整实验报告和图表（只在本地保存）；
- `.venv/`、模型缓存、jieba 缓存、`.env` 和 IDE 配置；
- `eval/results/` 中带完整检索上下文和模型回答的逐题日志（只保留汇总指标、检索明细与金标准映射）。

克隆后，请把 `Python scientific computing/slides/` 的 12 份 PDF 放回 `data/raw/Python scientific computing/slides/`，再按上面的步骤重建页面记录、chunks 和索引。若仓库仅用于课程提交且不公开，可以在本地把完整评测结果一并提交，但不要提交原始课程资料或任何 API 密钥。

## 已知限制

- 只使用了 slides，不包含课程代码、习题/答案、其他课程和缺失的第 11 讲；2 个纯图示页面未索引。
- PDF 抽取不保留代码缩进；图示、公式的完整视觉信息未做 OCR/多模态处理。
- 评测集只有 30+10 题，由同一人标注；题目措辞与课件术语较接近，可能对 BM25 有利。
- 引用校验只保证编号来自本次检索，不能完全保证语义蕴含；人工核对仍然必要。
- top-k 每个设置只运行一次，结论不应当作统计显著性的普遍规律。
- rerank 的 30 题检索评测在 CPU 上约需 6 分钟（约 13 秒/题，候选约 34 条）；交互场景下首次加载模型还会增加约 10–20 秒。
- 多路召回与 rerank 目前只验证了检索指标；生成端 30+10 题尚未针对 hybrid 重跑，且 rerank 结果受候选池与模型选型影响，不能把本表的排序收益当成统计结论。
