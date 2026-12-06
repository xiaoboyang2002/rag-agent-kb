# RAG + Agent 知识库问答系统（FastAPI 文档知识库）

基于 **FastAPI + Ollama（本地 Qwen）+ bge-m3 Embedding + ChromaDB + SQLite** 的检索增强问答服务，
语料为 FastAPI 官方英文文档（123 篇 Markdown）。支持流式 SSE 回答、引用溯源、Agent 工具调用、多轮会话记忆，
并提供 150 题三层对照评测（常规题 / 文档已改版题 / 应拒答题；无 RAG / 有 RAG / RAG + 精排），
检索层为 **向量召回 ∪ 语料级 BM25（RRF 融合）→ 混合精排** 两级设计。

> 无 Docker、无 GPU、无付费服务依赖，一台普通笔记本即可完整跑通。

## 1. 架构图

```mermaid
flowchart LR
    subgraph Client
        W["浏览器 / curl / 前端"]
    end

    subgraph API[FastAPI]
        R1["POST /chat (SSE)"]
        R2["POST /chat/answer"]
        R3["POST /ingest /documents /sessions"]
    end

    subgraph Service
        QA[QAService 编排]
        AG[Agent 工具规划]
        RT[Retriever]
        BM[BM25 语料索引]
        RR[Reranker 混合精排]
        MEM[Memory 会话记忆]
        LLM[LLMClient]
        EM["Embedder"]
        IG["IngestService"]
        APIC["call_api"]
    end

    subgraph Storage
        CH[(ChromaDB 向量库)]
        DB[(SQLite 文档会话)]
        OL["Ollama qwen3.5:9b / bge-m3"]
    end

    W --> R1 & R2 & R3
    R1 & R2 --> QA
    R3 --> IG --> CH & DB
    QA --> AG
    AG --> RT
    AG --> MEM
    AG --> APIC
    QA --> RT --> CH
    RT --> BM
    RT --> RR
    QA --> MEM --> DB
    QA --> LLM --> OL
    RT --> EM --> OL
```

**请求链路（/chat）**

1. （可选）Agent 用 LLM 规划是否调用工具：`query_db`（按文档检索）、`call_api`（调内部接口）、`memory`（查会话历史）
2. 问题 → bge-m3 向量化 → Chroma 召回 Top-20，并行跑语料级 BM25 取 Top-20 → RRF 融合扩候选池 → 混合精排（向量分 + BM25 词面分）取 Top-5
3. 组装 Prompt：系统提示 + 会话历史 + 工具结果 + 上下文（带编号）+ 问题
4. Ollama 流式生成，SSE 依次推送 `sources`（引用来源）→ `token`（增量文本）→ `done`（延迟统计）
5. 问答回写 SQLite 会话记忆

## 2. 目录结构

```
rag-agent-kb/
├── app/
│   ├── main.py                 # FastAPI 入口，CORS / 日志 / 路由注册
│   ├── config.py               # pydantic-settings 读取 .env
│   ├── logging_conf.py         # 统一日志（控制台 + 文件）
│   ├── models/schemas.py       # Pydantic 请求/响应模型
│   ├── routers/                # 接口层
│   │   ├── deps.py             #   依赖注入（可被测试覆盖）
│   │   ├── health.py           #   GET /health, /documents/stats
│   │   ├── ingest.py           #   POST /ingest, GET/DELETE /documents, /sessions
│   │   └── chat.py             #   POST /chat (SSE), /chat/answer (JSON)
│   ├── services/               # 业务层
│   │   ├── loader.py           #   Markdown/PDF 解析（带解析日志）
│   │   ├── chunker.py          #   按标题层级语义切片，代码块不拆
│   │   ├── embedder.py         #   Ollama /api/embed（带 query 向量缓存）
│   │   ├── vector_store.py     #   ChromaDB 持久化 + 文档过滤 + 分数回查
│   │   ├── text_tokens.py      #   中英混合切词（精排 / BM25 共用，含停用词表）
│   │   ├── bm25_index.py       #   语料级 BM25（全语料 IDF，标题加权），给混合召回用
│   │   ├── reranker.py         #   none / hybrid / crossencoder（IDF 加权 BM25）
│   │   ├── query_expander.py   #   中文问题追加英文领域词（仅用于词面通路）
│   │   ├── retriever.py        #   召回 + RRF 融合 + 精排
│   │   ├── llm.py              #   Ollama chat（流式 / 非流式 / tools）
│   │   ├── memory.py           #   SQLite 多轮会话
│   │   ├── agent.py            #   Tool Calling（query_db / call_api / memory）
│   │   ├── ingest.py           #   解析→切片→向量化→入库 编排
│   │   └── qa_service.py       #   问答编排（Prompt、SSE、记忆）
│   └── repositories/doc_repo.py  # 文档元数据访问层
├── scripts/
│   ├── fetch_corpus.py         # 下载 FastAPI 官方文档（jsDelivr 主源）
│   └── build_index.py          # 全量构建索引（--reset 清空重建）
├── eval/
│   ├── eval_set.jsonl          # 150 题三层：A 常规 / B 文档已改版 / C 应拒答（layer + judge 字段）
│   ├── run_eval.py             # 三组对照评测，输出 JSON + Markdown（支持 --reuse / --rejudge）
│   ├── retrieval_eval.py       # 只测检索链路：Hit@K / MRR
│   ├── retrieval_ab.py         # 检索层 4 配置 A/B（向量/混合 × 有无精排）+ 救回/丢失明细
│   ├── compare_reports.py      # 两份报告逐题翻转对比
│   └── reports/                # 评测报告
├── tests/                      # pytest 单元测试（24 个）
├── data/                       # corpus / chroma / sqlite / logs（不入库）
├── .env.example
├── requirements.txt
└── README.md
```

## 3. 环境准备

| 依赖 | 版本/说明 |
|---|---|
| Python | 3.11+（实测 3.13） |
| Ollama | 已安装并运行（`ollama serve`），地址 `http://localhost:11434` |
| 模型 | `ollama pull qwen3.5:9b`（LLM，可用任意本地模型）、`ollama pull bge-m3`（Embedding，1.2GB） |

```powershell
cd rag-agent-kb
python -m venv .venv ; .\.venv\Scripts\Activate
pip install -r requirements.txt
copy .env.example .env       # 按需修改模型名
```

## 4. 启动步骤

```powershell
# ① 下载语料（123 篇，约 0.7MB）—— 已随仓库附带，可跳过
python scripts/fetch_corpus.py

# ② 构建向量索引（首次约 6 分钟，之后增量）
python scripts/build_index.py --reset

# ③ 启动服务
uvicorn app.main:app --reload --port 8000
# Swagger: http://127.0.0.1:8000/docs

# ④ 流式提问（PowerShell）
curl.exe -N -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" `
  -d '{\"question\":\"如何声明必填的查询参数？\",\"session_id\":\"demo\",\"mode\":\"rag\",\"rerank\":true,\"use_agent\":false}'
```

SSE 返回示例：

```
event: sources
data: {"sources":[{"idx":1,"source":"tutorial/query-params.md","title":"Query Parameters","score":0.83,"snippet":"..."}],"tool_calls":[]}

event: token
data: {"t":"在"}

event: token
data: {"t":" FastAPI"}

event: done
data: {"latency_ms":4210,"mode":"rag","rerank":true,"n_sources":5,"tools":[]}
```

## 5. 接口一览

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 服务状态、Ollama 连通性、向量库切片数 |
| GET | `/documents/stats` | 文档数 / 切片数 / 总字符数 |
| POST | `/ingest` | 入库指定路径或目录（`{"paths":["data/corpus"],"reset":false}`） |
| GET | `/documents` | 已入库文档列表 |
| DELETE | `/documents/{doc_id}` | 删除文档及其向量 |
| GET | `/sessions` / `/sessions/{id}/messages` | 会话列表 / 历史消息 |
| POST | `/chat` | SSE 流式问答（`mode`: rag / no_rag；`rerank`；`use_agent`；`top_k`） |
| POST | `/chat/answer` | 同 `/chat` 但返回 JSON，评测用 |

## 6. 测试与评测

```powershell
python -m pytest                       # 24 passed（切片器 6 / 检索链路 9 / API 4 / 会话记忆 5）
python -m pytest --cov=app             # 覆盖率 66%
python eval/run_eval.py --limit 10     # 先跑 10 题子集（本机 9B 模型约 15 分钟）
python eval/run_eval.py                # 全量 150 题 × 3 组（本机约 5 小时）；每 5 题落盘，挂了用 --resume 接着跑
python eval/run_eval.py --modes rag,rag_rerank --hybrid-recall   # 混合召回条件下的答案级对比（约 2 小时）
python eval/run_eval.py --layer C_refuse --modes no_rag,rag_rerank   # 只跑某一层 / 某几组
python eval/run_eval.py --rejudge eval/reports/eval_<日期>.json   # 修改评测集标签或判定规则后离线重判，不再调用 LLM
python eval/retrieval_eval.py        # 只测检索（不调 LLM）：Hit@1/3/5、MRR，约 5 分钟
python eval/retrieval_ab.py          # 检索层 4 配置对比 + 救回/丢失明细，约 4 分钟
```

### 评测结果（150 题三层，Ollama qwen3.5:9b + bge-m3，2026-11-29）

| 模式 | 全题正确率 | A 常规题（49） | B 文档已改版题（51） | C 应拒答题（50） | 引用 Hit@5 | 平均延迟 |
|---|---|---|---|---|---|---|
| 无 RAG（纯 LLM） | 61.3% | 91.8% | 64.7% | 28.0% | — | 30.9 s |
| 混合召回（无精排） | 92.0% | 91.8% | 94.1% | 90.0% | 90.0% | 24.5 s |
| **混合召回 + 精排** | **94.7%** | **93.9%** | 94.1% | 96.0% | **94.0%** | 23.5 s |
| 向量召回 + 精排（对照） | 94.0% | 89.8% | 92.2% | 100% | 91.0% | 43.6 s |

- **精排这次是正收益**：同一套混合召回下，加精排 94.7% > 不加精排 92.0%（多对 4 题）。原因是 BM25 会把词面相似但语义一般的片段捞进候选池，不精排就直接挤掉正确片段（混合召回无精排因此比纯向量无精排还差 2.7pt）；精排负责洗掉这层噪声。
- **第一阶段的问题定位**：旧配置“有 RAG 94.7% vs 加精排 94.0%”是噪声，不是精排失效——#12/#13/#82 的期望文档在两种模式 top-5 里都不存在，精排只是把同一堆错误候选重新排序。修复办法是把候选池做宽（语料级 BM25 + RRF）。
- **检索层 A/B（100 道有期望文档的题）**：向量召回 Hit@5 90% → 混合+精排 **94%**，救回 #12/#19/#25/#82、丢失 0 题；代价是 Hit@1 77%→74%、MRR 0.821→0.819（BM25 候选把部分对的 top-1 挪到 2–5 位，但答案用 top-5 上下文）。
- **B 层**考文档近期改过的内容（JWT 改用 PyJWT、WSGI 中间件改从 a2wsgi 导入、SSE 用 `fastapi.sse`、`max_body_size` 等）：纯 LLM 有 18/51 道凭旧记忆作答或直接编造 API，RAG 两组只错 3 道。
- **C 层**是语料里没写的内容：纯 LLM 36/50 道给出具体配置（其中 26 道先承认“没有内置”再编代码），RAG 基本全部明确拒答；本轮 2 道（#138/#148）因温度 0.2 的随机性答成了“存在该中间件”，同配置重跑可正确拒答，属生成波动。
- **剩余 8 道错题归因**：召回 3 道（#13 被精排挤出前 5，`body.md` 本是向量 top-1；#90/#150 期望文档不在候选池）、生成 3 道（#1/#44/#76 引用里有正确文档但答案组织错或过度拒答）、C 层波动 2 道——瓶颈已从检索转到 9B 模型的答案组织与拒答边界。
- 判定规则经过人工复核修订：关键词误杀（#54/#76/#80/#83）、“开头说没找到但括号里带出关键词”的假阳性（#1/#82/#98）、误放入拒答层的 #150（Trio 其实写在 `async.md`）均已修正；3 处自动规则无法判断的改判记录在 `eval/manual_overrides.json`。复核后另随机抽检 12 道“判对”的题，全部属实。

> 延迟受本机硬件限制（9B 模型 CPU/GPU 混合加载，6GB 显存下与 bge-m3 争抢）；本轮把 query 向量预先批量算好缓存，评测从 85 s/题恢复到 23–24 s/题。检索链路本身 < 1 s。
> 历史：首轮 50 题结果为 92% / 96% / 94%（`eval_20261128_1008.md`），差异在噪声内，这正是扩到 150 题并分层的原因；旧 150 题（纯向量召回）为 61% / 94.7% / 94.0%（`eval_20261129_0932_rejudged.md`）。过程记录见 `eval/reports/analysis.md` 第 4、6、7 节。
> 详细逐题结果见 `eval/reports/eval_20261129_2209_hybrid.md`（混合召回版）与 `eval_20261129_0932_rejudged.md`（纯向量版）。

## 7. 分阶段完成情况

| 阶段 | 内容 | 本地验证 |
|---|---|---|
| 1 | Markdown/PDF 解析 → 标题层级切片（900 字 / 重叠 120）→ bge-m3 → Chroma + SQLite | `python scripts/build_index.py --reset`，日志逐文件记录切片数；`GET /documents/stats` |
| 2 | 向量召回 Top-20 → 混合精排 Top-5 → 流式 SSE `/chat`，首帧带引用来源 | `curl -N .../chat`，观察 `sources → token… → done` |
| 3 | Agent Tool Calling：`query_db` / `call_api` / `memory`（Redis 替代为 SQLite） | `"use_agent":true` 提问「我上一个问题是什么」，`sources` 事件里可见 `tool_calls` |
| 4 | 50 题评测集 + 三组对照 + 报告 | `python eval/run_eval.py` |
| 5 | 评测集扩到 150 题三层（常规 / 文档已改版 / 应拒答），新增拒答判定、分层报告、断点续跑；人工复核修订判定规则 | `python eval/run_eval.py --tag _150`，报告 `eval/reports/eval_20261129_0932_rejudged.md` |
| 6 | 解决“加精排反而不如不加”：新增语料级 BM25（全语料 IDF）+ RRF 混合召回扩候选池，精排转为正收益；补 query 向量缓存修复评测反复换模型 | `python eval/retrieval_ab.py`、`python eval/run_eval.py --hybrid-recall`，报告 `eval/reports/eval_20261129_2209_hybrid.md` |

### 两周日级排期（项目一）

| 天 | 任务 | 产出 |
|---|---|---|
| D1 | 环境准备：Ollama + 模型、Chroma、SQLite、项目骨架、.env、日志 | `uvicorn` 能起、`/health` 可用 |
| D2 | 语料抓取（FastAPI 文档 123 篇）、Markdown 清洗、标题层级切片器 | `chunker.py` + 单测 |
| D3 | bge-m3 Embedding、Chroma 持久化、入库流水线、解析日志 | `build_index.py`，1440 片段 |
| D4 | 召回 + 混合精排（hybrid / crossencoder 可切换）、检索单测 | `retriever.py`、`reranker.py` |
| D5 | Ollama 流式客户端、Prompt 组装、SSE `/chat`、引用来源 | 流式问答可用 |
| D6 | API 层补全：ingest / documents / sessions，Swagger 校验，API 单测 | 19 个单测通过 |
| D7 | 休整 / 补 README 架构说明、整理踩坑记录 | README 初稿 |
| D8 | Agent Tool Calling：`query_db` / `call_api` / `memory` 三工具 + 规划提示 | `agent.py` |
| D9 | 多轮会话记忆（SQLite）、会话接口、记忆回退策略 | 多轮问答验证通过 |
| D10 | 端到端联调：SSE、工具调用、中文路径 / NaN 向量等兼容问题修复 | 全链路冒烟通过 |
| D11 | 构造评测集（问题 / 期望文档 / 关键词组），后扩到 150 题并分常规 / 文档已改版 / 应拒答三层 | `eval/eval_set.jsonl` |
| D12 | 评测脚本：三组模式、准确率 / Hit@5 / 延迟统计、Markdown 报告 | `run_eval.py` |
| D13 | 跑全量评测，分析失败题，调 Prompt / top_k / 精排权重 | 评测报告 v1 |
| D14 | 复跑评测定稿、README 收尾、代码整理提交 | 交付物齐全 |

## 8. 关键设计说明

- **切片**：按 Markdown 标题层级切 section，标题路径（`Doc > H2 > H3`）作为元数据，代码块不拆分；过长的 section 再按段落打包到 900 字并保留 120 字重叠。
- **混合召回**：向量通路（Chroma Top-20）+ 词面通路（语料级 BM25 Top-20）用 RRF（`1/(60+rank)`）融合扩池，再交给精排；BM25 的 IDF 用**全语料**统计（不能用精排那种候选内 IDF，否则稀有词在 20 条候选里没有区分度），标题 token 权重 ×2。只在 BM25 通路出现的候选会用 `scores_for()` 回查已存向量补余弦分，避免被精排当最低分丢掉。默认 `HYBRID_RECALL=true`（与精排绑定，单独关精排会掉点，代码会打 warning）；单测里用 `tests/conftest.py` 夹具关掉，避免 FakeStore 没有 collection。
- **精排**：`hybrid` 模式 = 向量分（软跨度归一化）× 0.7 + IDF 加权 BM25 词面分 × 0.3；出现在 >60% 候选里的泛词权重归零，中文按单字 + 双字切分，标题命中 ×2；中文问题经 `query_expander` 追加英文领域词但只进词面通路、不改向量召回。完全离线零额外依赖；`crossencoder` 模式可切换到 `bge-reranker-v2-m3`（需 `sentence-transformers`）。
- **记忆**：会话存 SQLite，注入最近 6 轮（每条截断 800 字），评测时每题独立 session 避免串扰。
- **可替换性**：无 Docker 环境下 Chroma 替代 pgvector、SQLite 替代 Redis；接口签名不变，项目二部署时可直接换成 PostgreSQL(pgvector) + Redis。
- **Windows 中文路径坑**：ChromaDB 1.x 在含中文的绝对路径下只会写 sqlite、不写 HNSW 索引文件（重启后报 `Error loading hnsw index`）。`vector_store.resolve_chroma_path()` 会自动把路径转成相对项目根目录的 ASCII 路径，因此**请始终在项目根目录下启动** `uvicorn` / `build_index.py`；`build_index.py` 结尾会校验 `.bin` 索引文件确实落盘。
- **Docker 说明**：项目一不依赖 Docker；`docker-compose` 将在项目二（全栈部署）中提供。
