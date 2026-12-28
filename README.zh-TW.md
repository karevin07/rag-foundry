# RAG Foundry

[English](README.md) | **繁體中文**

生產級技術文件 **RAG + LangGraph** 工作台，核心結合 **PostgreSQL 16（`pgvector`）混合檢索**、**兩階段重排器（Reranker）**、**多輪追問上下文重寫**、**SSE 即時串流**、**內嵌引用驗證**、**SQL 層級 ACL 權限隔離**與**自動化評測套件**。

預設可在 **100% 離線、零 API Key** 的環境下完整執行（確定性特徵雜湊向量、啟發式重排器與 grounded mock chat model），並可透過環境變數無縫切換至 **OpenAI** 或 **Gemini**。同時支援 **EN／繁中雙語介面切換**與**跨語系繁體中文提問**（以共享的中英工程詞彙橋接字典精準檢索英文技術文件並附上可驗證原文引用）。

> **線上互動 Demo（GitHub Pages 繁中介面）：** [https://karevin07.github.io/rag-foundry/?lang=zh-TW](https://karevin07.github.io/rag-foundry/?lang=zh-TW) — 於瀏覽器端執行離線 **Mock 引擎**（零安裝體驗混合 RRF、啟發式重排、ACL 隔離、多輪追問重寫、跨語系繁中提問、模擬 SSE 與 28 題四模式評測表）。若需真實 **PostgreSQL 16（`pgvector` HNSW）** 與 **OpenAI／Gemini** 供應商，請使用下方 [Docker Compose 快速啟動](#快速啟動docker-compose)。

![RAG Foundry 互動測試台 — 混合檢索、重排、引用驗證與 LangGraph 軌跡](docs/screenshots/playground-rag.png)

## 系統架構

```mermaid
flowchart TD
    Docs["合成 Markdown 技術文件語料\n(data/sample_docs 共 13 篇)"] --> Parser["Frontmatter 解析 + SHA-256 雜湊"]
    Parser --> Chunker["結構感知 Markdown 切塊\n(保留 section_path + overlap)"]
    Chunker --> Ingest["冪等交易式匯入管線"]
    Ingest --> PG[("PostgreSQL 16 + pgvector\ndocuments | document_chunks\nHNSW + tsvector GIN + acl_tags GIN")]

    User["使用者 / 雙語 Web UI / API / SSE"] --> MW["X-Request-ID Middleware +\n結構化 JSON 查詢日誌"]
    MW --> API["FastAPI 服務 (127.0.0.1:8084)\nPOST /query | POST /query/stream"]
    API --> History["載入近期對話歷史\n(依 conversation_id 查 query_traces)"]
    History --> Analyze["LangGraph: analyze_query\n(中英詞彙橋接 + 追問重寫 -> standalone_query)"]
    Analyze --> Retrieve["hybrid_retrieve\npgvector cosine + ts_rank_cd + RRF\n(SQL acl_tags && category 過濾，3x 候選池)"]
    PG --> Retrieve
    Retrieve -->|enable_rerank=true| Rerank["rerank_evidence\n(HeuristicReranker / LLMReranker + MMR 多樣性)"]
    Retrieve -->|enable_rerank=false| Grade
    Rerank --> Grade["grade_evidence\n(概念覆蓋率 + 訊號門檻 + 安全底線)"]
    Grade -->|證據足夠| Generate["generate_cited_answer\n([doc_id#chunk_idx] + 生成後引用驗證)"]
    Grade -->|證據不足且 retry < 1| Rewrite["rewrite_query\n(關鍵詞擴展)"]
    Rewrite --> Retrieve
    Grade -->|仍不足| Abstain["abstain\n(明確拒答避免幻覺)"]
    Generate --> Trace[("query_traces\nconversation_id, standalone_query, rerank_enabled,\n節點路徑、耗時、Tokens、成本")]
    Abstain --> Trace
    Eval["CLI: rag-foundry eval --compare\n(28 題 eval/golden_dataset.json)"] --> PG
    Eval --> EvalDB[("eval_runs\nHit@K, Recall@K, MRR, Fact Recall,\nCitation, Abstention, P50/P95")]
```

## 核心功能

- **冪等文件匯入管線**：解析 YAML frontmatter、追蹤 H1–H4 標題階層（`section_path`）、忽略程式碼區塊內的 `#` 註解、計算 SHA-256 `content_hash`，自動略過未異動文件，並在更新時於交易內原子置換切塊並遞增 `version`。
- **資料庫層級混合檢索與 ACL 隔離**：結合 `pgvector` HNSW 餘弦相似度（`m=16, ef_construction=64, hnsw.ef_search=100`）與加權 PostgreSQL `tsvector` 全文檢索（`ts_rank_cd`），以 **Reciprocal Rank Fusion（`rrf_k=60`）** 融合排序。權限標籤（`acl_tags && user_acl_tags`）與 `category` 篩選皆於 SQL `WHERE` 子句完成，未授權文件絕不進入重排器或 LLM。
- **可插拔兩階段重排器（`rerank_evidence`）**：
  - `RERANKER_PROVIDER=heuristic`（預設，`< 2 ms`、`$0`）：融合精確錯誤碼／設定鍵命中、片語雙詞組、實質詞彙覆蓋、章節標題對齊、RRF 先驗分數與 MMR 跨文件多樣性懲罰。
  - `RERANKER_PROVIDER=llm`（選用）：透過 OpenAI／Gemini 執行 listwise JSON 評分，解析失敗或錯誤時自動回退至 `HeuristicReranker`。
  - `RERANKER_PROVIDER=none`：跳過重排（亦可於單次請求透過 `enable_rerank` 切換）。
- **EN／繁中雙語 UI 與跨語系繁中提問**：
  - 頂部列提供 `EN / 繁中` 切換鈕（支援 `?lang=zh-TW` 與 `localStorage` 記憶，預設 `EN`），完整涵蓋狀態徽章、說明條、四個頁籤、所有欄位與 7 個快速範例。
  - Python 後端與靜態 Demo 共用同一份 `ZH_TERM_BRIDGES` 繁中工程詞彙橋接表與中文指代追問偵測，支援直接以繁體中文提問與多輪追問（如「那它的保留期限是幾天？」），並附上可驗證的英文原文引用。
- **多輪上下文重寫與 SSE 即時串流**：`conversation_id` 會自動從 `query_traces` 讀取近期輪次（或傳入顯式 `chat_history`），將指代不明追問重寫為 `standalone_query`。`POST /api/v1/query/stream` 串流輸出 `node_complete`、`answer_delta`、`final` 事件並同步寫入資料庫；`X-Request-ID` middleware 提供追蹤 ID 與單行 JSON 查詢日誌。
- **Corrective RAG 與內嵌引用驗證**：限制重試次數 `MAX_QUERY_RETRIES=1`、證據不足時明確拒答避免幻覺，生成時排除 `Section:` 標頭列，並逐一驗證每個 `[doc_id#chunk_idx]` 是否確實存在於檢索結果中。
- **零建置靜態互動 Web UI（`GET /`）**：純 HTML／CSS／JS 淺色工作台（可切換深色模式），支援多輪對話串與重設、SSE 串流節點亮燈、可點擊引用高亮對應片段卡（顯示 `vec / fts / rrf / rerank` 四種分數）、語料庫瀏覽、查詢軌跡與四模式評測表。
- **自動化四模式評測套件**：內建 28 題黃金評測集（`eval/golden_dataset.json`），涵蓋單文件查找、純語意改寫、精確識別碼／錯誤碼、跨文件整合、多輪追問、ACL 允許／拒絕配對與無解拒答題，計算 `Hit@K`、`Recall@K`、`MRR`、**`Fact Recall`**、`Citation Validity`、`Abstention Accuracy` 與 `P50/P95 Latency`。

## Web UI 截圖

### SQL 層級 ACL 隔離與明確拒答軌跡

當 `public` 權限呼叫者詢問受限的緊急存取 KMS 文件時，SQL `acl_tags && :tags` 會在檢索前攔截受限文件；LangGraph 經由一次有界 `rewrite_query` 重試後明確拒答，確保零洩漏：

![RAG Foundry ACL 拒絕與拒答軌跡](docs/screenshots/acl-abstention.png)

### 四模式評測比較儀表板（28 題、`Fact Recall`）

持久化至 `eval_runs` 的實測比較表，顯示 `hybrid_rrf_rerank` 在所有品質指標皆取得領先或並列最佳表現：

![RAG Foundry 四模式評測比較](docs/screenshots/eval-comparison.png)

## 設計取捨

| 決策項目 | 選擇方案 | 理由與取捨 |
|---|---|---|
| **向量資料庫** | PostgreSQL 16 + `pgvector` HNSW | 將向量、`tsvector`、`acl_tags`、軌跡、對話與評測集中於單一 ACID 資料庫，避免雙寫 ACL 漂移並簡化維運；規模超過 ~500 萬切塊或 >500 QPS 再評估獨立向量叢集。 |
| **兩階段檢索** | RRF（`k=60`）→ `3x` 候選池 → Reranker | 向量負責語意改寫召回，全文檢索精準命中錯誤碼（`NIM-ERR-4291`、`NIM-SCH-4091`、`NIM-DR-FENCE-01`）；啟發式重排僅增加約 5–8 ms 延遲即顯著提升 MRR、引用合法率與拒答準確率。 |
| **MMR 多樣性** | 重排階段施加溫和同文件懲罰 | 避免跨文件整合題的前 K 名全部被單一多切塊文件佔滿。 |
| **ACL 過濾** | SQL `acl_tags && :tags` | 於資料庫層先行過濾，早於重排與 Prompt 組裝；空 `acl_tags` 採取 fail-closed（回傳 0 筆）。 |
| **跨語系繁中支援** | 共享詞彙橋接表（Python + JS） | 維持單一真相來源與零額外模型依賴，在完全不破壞既有英文評測基線下支援繁中提問與中文多輪追問，並保留原文引用可供稽核。 |
| **有界 Corrective RAG** | 最多 1 次重寫重試 + 拒答 | 兼顧簡短／改寫問題的召回率與 LLM 成本延遲上限；明確拒答優於自信幻覺。 |

## 快速啟動（Docker Compose）

預設情況下，API 僅綁定 `127.0.0.1:8084`，PostgreSQL 僅於 Docker 內網互通（不對宿主機發布 5432 連接埠）。

```bash
# 1. 啟動 PostgreSQL (pgvector) 與 FastAPI 服務
docker compose up -d --build

# 2. 套用版本化 Alembic 遷移（0001 + 0002）
docker compose exec api /app/.venv/bin/alembic upgrade head

# 3. 匯入 13 篇原創合成 Nimbus Data Platform 文件
docker compose exec api /app/.venv/bin/rag-foundry ingest data/sample_docs

# 4. 重跑一次驗證冪等性（unchanged=13, chunks_written=0）
docker compose exec api /app/.venv/bin/rag-foundry ingest data/sample_docs

# 5. 執行 28 題四模式評測比較（vector_only / fts_only / hybrid_rrf / hybrid_rrf_rerank）
docker compose exec api /app/.venv/bin/rag-foundry eval --compare

# 6. 開啟互動 Web UI
# http://127.0.0.1:8084（或加上 ?lang=zh-TW 預設顯示繁體中文）
```

停止並清除容器與 volume：

```bash
docker compose down -v
```

### 切換供應商（OpenAI／Gemini／Reranker）

複製 `.env.example` 為 `.env`，設定對應環境變數後重啟服務：

```env
LLM_PROVIDER=openai          # mock | openai | gemini
EMBEDDING_PROVIDER=openai    # mock | openai | gemini
RERANKER_PROVIDER=heuristic  # heuristic | llm | none
OPENAI_API_KEY=<your-key>
# 或切換至 Gemini：
# LLM_PROVIDER=gemini
# EMBEDDING_PROVIDER=gemini
# GEMINI_API_KEY=<your-key>
```

> **提醒：** 變更 `EMBEDDING_PROVIDER` 或 `EMBEDDING_DIM` 時，需確認資料庫向量維度相符並重新匯入文件。

### 選用寫入端點保護

於 `.env` 設定 `API_TOKEN` 後，`POST /api/v1/documents/ingest` 會以常數時間比對（`hmac.compare_digest`）驗證憑證，呼叫端可透過 `Authorization: Bearer <token>` 或 `X-API-Token: <token>` 帶入。

## 本機開發（`uv`）

```bash
uv sync --python 3.12
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

若要執行 live PostgreSQL 整合測試（涵蓋 `0002` migration、13 篇冪等匯入、多輪 `conversation_id`、SSE 串流持久化、ACL 邊界與四模式評測寫入），請將 `TEST_DATABASE_URL` 指向已遷移的 `pgvector/pgvector:pg16` 資料庫：

```bash
uv run alembic upgrade head
TEST_DATABASE_URL=postgresql+psycopg://rag_foundry:<pass>@127.0.0.1:5432/rag_foundry_test \
  uv run pytest tests/test_postgres_integration.py -v
```

## CLI 指令參考

```bash
rag-foundry migrate [REVISION]                       # 執行 Alembic 資料庫遷移（預設：head）
rag-foundry ingest [PATH] [--json]                   # 冪等匯入 Markdown 文件
rag-foundry query "QUESTION" [--mode hybrid_rrf]     # 執行單輪或多輪 RAG 查詢
            [--conversation-id ID] [--rerank/--no-rerank]
            [--acl public] [--category ...] [--top-k 5] [--persist/--no-persist] [--json]
rag-foundry eval [--mode hybrid_rrf_rerank] [--compare]  # 四模式評測並寫入 eval_runs
            [--dataset eval/golden_dataset.json] [--top-k 5] [--output FILE] [--json]
rag-foundry export-demo [--output _site]             # 匯出 GitHub Pages 靜態 Mock Demo
            [--docs data/sample_docs] [--dataset eval/golden_dataset.json] [--top-k 5] [--json]
```

## HTTP API 參考

| 方法 | 路徑 | 用途 | 驗證 |
|---|---|---|---|
| `GET` | `/` | 單頁互動 Web UI（雙語、多輪、SSE、四分數片段卡） | 無 |
| `GET` | `/health` | 資料庫連線、schema 狀態、文件／切塊數與供應商資訊 | 無 |
| `GET` | `/api/v1/documents` | 列出已索引文件（支援 `category`、`acl_tag` 篩選） | 無 |
| `POST` | `/api/v1/documents/ingest` | 冪等匯入 JSON 文件清單或原始 Markdown | 選用 `API_TOKEN` |
| `POST` | `/api/v1/query` | 執行 LangGraph Corrective RAG（支援 `conversation_id`、`chat_history`、`enable_rerank`） | 無 |
| `POST` | `/api/v1/query/stream` | SSE 串流（`node_complete`、`answer_delta`、`final`），結束自動寫入軌跡 | 無 |
| `GET` | `/api/v1/traces` | 查詢近期軌跡（含 `conversation_id`、`standalone_query`、延遲、Tokens、成本） | 無 |
| `GET` | `/api/v1/eval/latest` | 取得最新四模式 `eval_runs` 比較結果（含 `fact_recall`） | 無 |

所有 HTTP 回應皆會回傳 `X-Request-ID`（沿用安全格式標頭或自動產生 UUID）。

## 實測評測數據（Phase 2）

於 PostgreSQL 16 + `pgvector` HNSW 隔離環境實測（ARM64 `aarch64`、Docker Compose、`eval/golden_dataset.json` **28 題**、`top_k=5`、**13 篇合成 Nimbus 文件／65 切塊**、離線 `mock` LLM、`deterministic-hash-384` embeddings、`heuristic` reranker，run group `3c6e5422-7ac6-4c03-93e7-a0023431adb6`）：

| 模式 | Rerank | Hit@5 | Recall@5 | MRR | Fact Recall | Citation Validity | Abstention Acc | P50 (ms) | P95 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| `vector_only` | `False` | 1.0000 | 1.0000 | 0.9783 | 0.7391 | 0.9130 | 0.9286 | 12.88 | 18.91 |
| `fts_only` | `False` | 1.0000 | 1.0000 | 0.9783 | 0.7826 | 0.9130 | 0.8929 | 11.94 | 15.79 |
| `hybrid_rrf` | `False` | 1.0000 | 1.0000 | 0.9783 | 0.7609 | 0.9130 | 0.9286 | 15.36 | 21.81 |
| `hybrid_rrf_rerank` | `True` | **1.0000** | **1.0000** | **1.0000** | **0.7826** | **0.9565** | **0.9643** | 20.69 | 33.83 |

*重點觀察：*
- `fts_only` 因關鍵詞偶發重疊，於 ACL 拒絕題出現一次誤放行（`Abstention Acc = 0.8929`）。
- `vector_only` 在精確事實覆蓋率較弱（`Fact Recall = 0.7391`）。
- `hybrid_rrf_rerank` 僅多出約 8 ms P50 延遲，即在**所有品質指標取得領先或並列第一**。

## 專案目錄結構

```text
alembic/                版本化資料庫遷移（0001 初始結構 + 0002 多輪／重排／fact_recall）
data/sample_docs/       13 篇 100% 原創合成 Nimbus Data Platform Markdown 技術文件
eval/                   28 題黃金評測集（含 expected_facts 與多輪追問測試）
src/rag_foundry/
  api/                  FastAPI 應用、X-Request-ID middleware、SSE 串流、認證與 Repository
  db/                   SQLAlchemy 2.0 ORM 模型與連線健康檢查
  eval/                 評測指標（含 fact_recall）與四模式比較執行器
  graph/                LangGraph Corrective RAG（追問重寫、重排、重試、串流、引用驗證）
  ingestion/            Frontmatter 解析、結構感知切塊與冪等匯入管線
  providers/            可切換 mock／OpenAI／Gemini 供應商、計價與中英詞彙橋接
  retrieval/            pgvector + FTS + RRF 混合檢索器與 Heuristic／LLM／NoOp 重排器
  web/                  純靜態雙語 HTML／CSS／JS 工作台與瀏覽器 demo_engine.js
  cli.py                Typer CLI 入口
  demo_export.py        GitHub Pages 靜態 Mock Demo 匯出器
tests/                  單元、工作流、重排、跨語系繁中、SSE／API 與 live Postgres 整合測試
```

## 語料與授權說明

- `data/sample_docs/` 下所有文件皆為虛構 **Nimbus Data Platform** 的 **100% 原創合成技術文件**，不含任何機密資料、個人資訊或第三方受版權保護內容。
- 本專案採用 [MIT License](LICENSE) 授權。
