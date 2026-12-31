# 本地课程知识库 RAG

本项目是一个面向本地课程资料的 RAG 问答系统：支持 PDF、PPTX、DOCX、Markdown（.md/.markdown）解析、规则切块、BM25 与 BGE+FAISS 向量检索；支持单路检索，也支持“BM25 + 向量多路召回 → RRF → BGE rerank”精排，再由 LLM 受约束生成并校验引用。资料库位于 `data/library/`，支持在 Streamlit 中上传文档，并按文件内容哈希增量重建变化的文档（删除旧 chunks、只重新 embedding 受影响的文件）。当前默认主设置仍为 BM25+heading+top-5；多路召回与 rerank 是可切换的实验模式（仅支持 heading）；尚未接入 OCR 与旧版 `.ppt`/`.doc`。

## 当前配置

- 初始语料：资料库 `data/library/Python scientific computing/slides/` 下的 12 份 PDF，共 628 页，清洗后得到 555 个可索引内容页；
- 支持格式：PDF、PPTX、DOCX、Markdown（`.md` / `.markdown`）；上传入口、扫描和解析均支持这些格式；
- 资料库：`data/library/` 是唯一原始文件目录；上传文件保存到 `data/library/uploads/`；`data/library_state/` 保存文档登记表、每文档 chunks/向量与发布快照；
- 初始 12 份 slides 的切块：固定长度 538 块（400 字符、60 字符重叠）和标题感知 555 块（每张内容幻灯片一块，带课程/幻灯片标题路径）；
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
.\.venv\Scripts\python.exe scripts\sync_library.py sync
```

把要入库的文档（PDF / PPTX / DOCX / Markdown）放进 `data/library/`（初始 12 份 slides 位于 `data/library/Python scientific computing/slides/`），`sync_library.py sync` 会扫描资料库并生成当前的版本化索引快照。首次同步需要为所有文档编码向量，CPU 上约需 3 分钟；之后只会重新处理新增/修改的文件。`--force` 可强制全部重建，`--retry-failed` 只重试失败文档，`status` 可查看登记表。`HF_HOME` 用于把 bge 模型缓存放在项目内；如果模型下载慢，可先设置 `$env:HF_ENDPOINT = "https://hf-mirror.com"`。

`data/processed/` 和 `data/index/` 是旧版流水线（`extract_slides.py` → `chunk_slides.py` → `build_index.py`）的产物，保留作复现/回退；只要存在 `data/library_state/current.json`，检索器就优先读取资料库快照。

### 2.1 资料库上传与增量同步

在 Streamlit 侧栏的“资料库”区域可以：

- 选择多个文件（PDF / PPTX / DOCX / Markdown）上传；默认保存到 `data/library/uploads/`，点击“上传并同步资料库”后立即重建索引；
- 上传同名文件会优先匹配 `uploads/<文件名>`，若资料库中恰有一个同名文件则匹配它；**内容相同**时跳过，**内容不同**时默认视为冲突，需要勾选“同名上传文件内容不同时覆盖”才会覆盖并触发修改；
- 直接修改/删除 `data/library/` 中的文件后，点击“扫描资料库并同步”，同步会报告新增/修改/删除/失败；
- 多格式解析规则见下方“2.2 多格式解析”；解析结果中的标题路径、幻灯片编号或章节位置会写入 chunk，供引用展示和 LLM 上下文使用；
- 单个文件解析或 embedding 失败会记录为 `failed`，不阻塞其他文件；该文件的旧 chunks 不会继续留在新索引中。失败文件默认不会自动无限重试；修复文件后重新上传/改动哈希，或点击侧栏“重试失败文件”，CLI 用 `sync --retry-failed`（`--force` 会重跑所有文档）；
- 每次发布都会写入新的 generation；查询只在切换完成后读取新快照，旧 chunks 不再被引用。
- `current.json` 是查询侧的唯一提交点；如果它存在但指向的快照损坏/缺失，检索会明确报错而不是静默回退旧索引，运行 `sync_library.py sync` 可重新发布修复。

### 2.2 多格式解析

| 格式 | 解析方式 | 引用位置 |
|---|---|---|
| PDF | 元数据 Creator 含 Beamer 时按原 slides 规则；否则按普通 PDF 保留所有有文本页面，不做 OCR | `物理页：N`（显示为“第 N 页”） |
| PPTX | 每张幻灯片一条记录；提取标题占位符、文本框（含列表）和表格；日期/页脚/页码占位符跳过；标题-only 幻灯片也保留 | `第 N 张幻灯片` |
| DOCX | 按 Word 的 Heading 1–9 / 标题 1–9 样式或 outlineLvl（含自定义样式及样式继承）组织章节；提取正文段落、列表和表格；Title 样式作为文档标题；仅含标题的章节也保留 | `章节：一级标题 > 二级标题`；无标题正文为“正文” |
| Markdown | 支持 YAML front matter 的 `title`、ATX/setext 标题层级、段落、列表、围栏/缩进代码块和 GFM 表格；原始 HTML 块跳过；仅含标题的章节也保留；UTF-8（含 BOM）优先，GB18030 回退 | `章节：一级标题 > 二级标题`；无标题正文为“正文” |

文档标题的取值顺序：PDF 元数据标题；PPTX 元数据标题；DOCX metadata title / Title 样式 / 首个一级标题；Markdown front matter `title` / 首个一级标题；最后回退文件名。DOCX/Markdown 没有稳定物理页，因此按“章节”定位；`page` 字段只是文档内序号，不用于展示。表格以 `单元格 | 单元格` 的文本形式入库；图片、图表、扫描内容不做 OCR/多模态提取。列表内容按段落文本保留，通常不保留项目符号/编号缩进；`fixed` 块跨多个章节时位置标签会合并章节名（过长时只保留首节与数量），需要更精确的章节引用建议用 `heading` 切块。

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

如果终端停在 `Email:` 提示，直接按回车留空即可继续启动（这是 Streamlit 首次运行提示）；项目内的 `.streamlit/config.toml` 已关闭该提示（该配置不纳入 Git），若换机器仍可在命令中加 `--browser.gatherUsageStats false --server.headless true` 跳过。

## 初始 12 份 slides 的评测结果

以下结果对应初始 12 份 slides；向资料库新增/修改文档会改变索引，需要重新评测。30 道可回答题 + 10 道无答案题的检索评测：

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

### 多路召回 + rerank 的生成端评测（heading，top-5）

| 配置 | 可回答题 answered | 可回答题 abstained | 无答案题正确拒答 | 证据覆盖@5 | 引用属于金标准 |
|---|---:|---:|---:|---:|---:|
| BM25 + heading + top-5 | 29 | 1（Q13） | 10/10 | 0.9500 | 31/39 |
| hybrid + heading + top-5 | 30 | 0 | 10/10 | 0.9667 | 31/47 |

生成端结果是有限的正向信号：hybrid 把基线漏检的 Q13 救回（Q13 证据块在 BM25 中排第 18，reranker 排到第 1），30 道可回答题全部回答，且逐条对照参考答案后均正确；10 道无答案题仍全部拒答，无 `invalid_grounding`、无 `finish_reason=length`。hybrid 的平均引用数从 1.34 增至 1.57，但引用的金标准命中数仍为 31 条；新增的 16 条非金标引用（基线为 8 条）逐条查看原文后均有支持，不能把 31/47=0.6596 直接理解为“引用准确率下降”。平均 prompt tokens 为 1245.2（基线 1214.7），completion tokens 为 173.2（基线 155.5）。

不过这只是**单次运行、同一批 30 题**的结果，增益主要来自 Q13 一题；Q10、Q30 的 top-5 证据覆盖仍各缺一条（0.5），只是已有片段足以答对；默认设置暂不因此切换。

## 目录结构

```text
app.py                     Streamlit 界面
scripts/                   资料库同步、评测、命令行问答、画图；旧版离线流水线脚本
src/rag/                   多格式解析/切块、资料库同步、引用展示、BM25、向量检索、多路召回与 rerank、受约束生成
data/library/              资料库唯一原始文档目录（PDF/PPTX/DOCX/Markdown，含 uploads/）
data/library_state/        文档登记表、每文档 artifacts、版本化快照（本地派生状态）
data/raw/                  原始资料
data/processed/            旧版页面记录与两套 chunks
data/index/                旧版 FAISS 索引、向量与 manifest
eval/                      30 题、10 道无答案题及评测结果
reports/                   本地实验报告与图表（不纳入 Git）
docs/                      审计与探索记录
```

## 仓库内容说明

仓库只推送代码、评测题目和必要的汇总结果，不包含：

- `data/raw/` 中的课程原始 PDF/PPT；
- `data/library/` 中的资料库原始文档与上传文件；
- 可由 `sync_library.py` 重建的 `data/library_state/`，以及旧版 `data/processed/`、`data/index/`；
- `reports/` 中的完整实验报告和图表（只在本地保存）；
- `.venv/`、模型缓存、jieba 缓存、`.env` 和 IDE 配置；
- `eval/results/` 中带完整检索上下文和模型回答的逐题日志（只保留汇总指标、检索明细与金标准映射）。

克隆后，请把要入库的文档（PDF / PPTX / DOCX / Markdown）放到 `data/library/`（例如保持 `Python scientific computing/slides/` 目录结构），再执行 `scripts/sync_library.py sync` 重建当前快照。旧版流水线可从 `data/raw/` 的原始资料重建，不参与新资料库的当前索引。若仓库仅用于课程提交且不公开，可以在本地把完整评测结果一并提交，但不要提交原始课程资料或任何 API 密钥。

## 已知限制

- 当前初始语料只包含 slides，不包含课程代码、习题/答案、其他课程和缺失的第 11 讲；2 个纯图示页面未索引；新上传的文档会扩展语料范围。
- PDF 抽取不保留代码缩进；图示、公式的完整视觉信息未做 OCR/多模态处理。
- 资料库支持 PDF、PPTX、DOCX、Markdown；扫描 PDF、纯图片文档或空文档会标记为 `failed`，需要后续 OCR。旧版 `.ppt`/`.doc` 不支持，请先另存为 `.pptx`/`.docx`。
- PPTX 仅提取幻灯片标题/文本/表格，不提取演讲者备注、图表数据、SmartArt 或图片文字；DOCX 不提取页眉页脚、文本框、批注、脚注和图片文字；Markdown 跳过原始 HTML 块。复杂版式仍可能丢失结构或顺序信息。
- DOCX/Markdown 按标题层级定位（章节），不提供物理页码；PPTX 以幻灯片编号定位。
- 上传文件只有在点击“上传并同步资料库”后才会入库；外部直接修改文件需点击“扫描资料库并同步”。当前没有后台文件监听，也没有删除按钮，删除可在资料库目录中操作后同步。
- 上传与同步在请求线程中同步执行；大文件/首次全量同步会等待较久。单次同步使用独占锁，不允许并发写。
- 增量按文档粒度重建：未修改文档复用 chunks 与向量，但 FAISS 快照仍会从 active chunks 重新构建（当前规模很小）。后续文档量很大时可换 `IndexIDMap2` 或向量数据库。
- 评测集只有 30+10 题，由同一人标注；题目措辞与课件术语较接近，可能对 BM25 有利。
- 引用校验只保证编号来自本次检索，不能完全保证语义蕴含；人工核对仍然必要。
- top-k 每个设置只运行一次，结论不应当作统计显著性的普遍规律。
- rerank 的 30 题检索评测在 CPU 上约需 6 分钟（约 13 秒/题，候选约 34 条）；交互场景下首次加载模型还会增加约 10–20 秒。
- hybrid 已跑一轮生成端 30+10 题，30 条回答为单次人工核对正确；但只有单次运行、同批 30 题，且 rerank 结果受候选池与模型选型影响，不能把本表的收益当成普遍或统计结论。
- 当前评测结果对应原始 12 份 slides；向资料库新增/修改文档会改变索引，需要重新跑检索与问答评测，旧指标不能直接沿用。
