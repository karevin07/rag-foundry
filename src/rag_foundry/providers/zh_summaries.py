# ruff: noqa: E501
"""Per-chunk Traditional Chinese (Taiwan) factual summaries for offline mock RAG answers.

Each entry is keyed by ``citation_id`` (``doc_id#chunk_index``) and derived strictly from
that single chunk's English source text so ACL filtering and citation provenance remain intact.
"""

from __future__ import annotations

CHUNK_ZH_SUMMARIES: dict[str, tuple[str, ...]] = {
    # nim-arch-lakehouse (7 chunks)
    "nim-arch-lakehouse#0": (
        "Nimbus Data Platform 採用建構於物件儲存與 **Apache Iceberg** 之上的三層獎牌（medallion）資料湖倉架構。",
        "每批匯入事件依序經過 **Bronze**（不可變原始事件）、**Silver**（去重、綱要驗證與個資遮罩）及 **Gold**（BI 與 ML 精選聚合層）。",
    ),
    "nim-arch-lakehouse#1": (
        "Bronze 青銅層以 `event_date` 與 `source_tenant` 分區存放附加式（append-only）Parquet 檔案，目標大小為 **128 MB 至 256 MB**。",
        "Bronze 層標準物件儲存保留期限為 **90 天（90 days）**，到期後自動轉入冷歸檔儲存。",
        "遇未識別欄位時會寫入 `_extra_json` 欄位，避免因結構飄移（schema drift）中斷匯入。",
    ),
    "nim-arch-lakehouse#2": (
        "Silver 白銀層強制執行註冊於 Nimbus Schema Registry 的 Avro/JSON Schema 合約，並依 `(tenant_id, event_id)` 在 **24 小時滑動水位線**內去重。",
        "下游讀取前必須先套用 `nim-gov-rbac-pii` 規範的欄位級遮罩與權杖化（tokenization）。",
        "Silver 層保留期限：受監管的財務與稽核資料流為 **365 天（365 days）**，遙測資料流為 **180 天（180 days）**。",
    ),
    "nim-arch-lakehouse#3": (
        "Gold 黃金層提供符合業務領域的星狀綱要與每日物化匯總表，並於 Silver SLA 檢查通過後更新。",
        "查詢引擎讀取綁定 Iceberg snapshot tag 的快照，確保盤中回填期間儀表板結果仍可重現。",
    ),
    "nim-arch-lakehouse#4": (
        "持續串流寫入會產生大量小型 Parquet 檔，影響查詢規劃延遲並增加物件儲存列舉呼叫。",
        "Nimbus 每 30 分鐘排程非同步 **`rewrite_data_files`** 壓縮作業，觸發門檻為 **`trigger_small_file_count = 500`** 個小檔，目標檔大小 **256 MB**。",
        "壓縮政策設定 **`max_concurrent_tasks = 8`**、快照過期時間 **72 小時**，以及孤兒檔清理週期 **7 天**。",
    ),
    "nim-arch-lakehouse#5": (
        "每個倉儲叢集的壓縮並發上限為 **`max_concurrent_tasks = 8`**（**8 concurrent tasks**），用以防止 `nim-pm-2026-09` 記錄的寫入放大風暴。",
        "若資料表未壓縮小檔超過 **2,000 個**，系統會自動暫停非關鍵回填 DAG 並觸發 `lakehouse_small_files_high` 告警。",
    ),
    "nim-arch-lakehouse#6": (
        "冪等重播採用以 `(event_date, source_tenant)` 為範圍的確定性分區覆寫機制。",
        "超過 **30 天（30 days）** 的歷史回填作業必須於獨立的 **`batch-backfill`** 運算資源池執行，確保正式環境 Silver SLA 不受干擾。",
    ),
    # nim-runbook-streaming-sla (5 chunks)
    "nim-runbook-streaming-sla#0": (
        "**Bronze Kafka 匯入延遲**：p95 端到端須低於 **45 秒（45 seconds）**，連續 5 分鐘達 **120 秒（120 seconds）** 即觸發呼叫告警。",
        "**Silver Airflow DAG 新鮮度**：每小時編排 DAG 須於整點後 **15 分鐘（15 minutes）** 內完成（`sla_miss_timeout = 15m`）。",
        "**Gold 儀表板發布**：每日業務匯總須於 **06:00 UTC** 前完成且零未解決綱要違規。",
    ),
    "nim-runbook-streaming-sla#1": (
        "正式環境 Kafka topic 預設配置 **12 個分區**、`replication.factor = 3` 與 `min.insync.replicas = 2`。",
        "反序列化或綱要驗證失敗的毒丸訊息經 **3 次指數退避重試**（2s、8s、30s）後，會導向 `<topic>.dlq` 死信佇列避免阻塞分區 offset。",
    ),
    "nim-runbook-streaming-sla#2": (
        "當 Kafka 積壓超過 **120 秒（120 seconds）** 時，先確認受影響 partition leader 的 CPU 與網路飽和度，並檢查上游是否觸發 API 限流或超過 **25,000 events/sec**。",
        "可將 `nimbus-silver-ingestor` 擴展至最多 **12 個副本**（每分區 1 副本）；若 DLQ 寫入量超過總流量 **1%** 須立即呼叫 schema 負責人。",
    ),
    "nim-runbook-streaming-sla#3": (
        "當 Airflow DAG 逾越 **15 分鐘** SLA 時，須區分佇列等待與任務執行耗時，並確認 Iceberg 壓縮未耗盡 `max_concurrent_tasks` 或引發鎖競爭（`nim-pm-2026-09`）。",
        "若單一分區任務出現 `NIM-ERR-5302`（暫時性儲存逾時），僅需清除該對應任務實例即可，不必重啟整條 DAG。",
    ),
    "nim-runbook-streaming-sla#4": (
        "**Sev-1**（積壓 > **10 分鐘**或錯過 Gold **06:00 UTC** SLA）：立即呼叫 `pager:streaming-sre` 並開啟事故指揮橋接。",
        "**Sev-2**（積壓 **2–10 分鐘**或 DLQ 暴增 > **1%**）：通知 `#nimbus-streaming-ops` 並於 **15 分鐘**內指派分流負責人。",
    ),
    # nim-adr-pgvector (6 chunks)
    "nim-adr-pgvector#0": (
        "Nimbus 內部技術知識助理管理 **100k–500k** 個文件切塊，需同時滿足 ACL 交易一致性、持續寫入更新效率及免額外維運向量資料庫。",
        "目標效能為在低於 **50 ms** 的 p95 查詢延遲下達成 **Recall@10 >= 0.95**。",
    ),
    "nim-adr-pgvector#1": (
        "獨立向量資料庫（Qdrant／Milvus）雖適合超過 **1,000 萬**向量的高吞吐場景，但需與 PostgreSQL ACL 雙寫同步，會產生最終一致性空窗。",
        "此外還得額外維運與備份另一座有狀態叢集，提高系統複雜度。",
    ),
    "nim-adr-pgvector#2": (
        "PostgreSQL `pgvector` **IVFFlat** 雖可保留單一 ACID 資料庫，但必須在載入代表性資料後訓練叢集中心點（`lists = 100–500`）。",
        "當語料分布改變或持續新增類別時，IVFFlat 召回率會大幅下降，且在頻繁更新下需定期重建索引。",
    ),
    "nim-adr-pgvector#3": (
        "採用單一 **PostgreSQL 16** 實例同步保存向量、`tsvector` 全文索引、`acl_tags` 與稽核軌跡，具強交易保證。",
        "**HNSW** 可直接處理增量寫入與原子切塊替換，不需重訓叢集中心點。",
        "結合餘弦相似度與 `ts_rank_cd` 的 **Reciprocal Rank Fusion（`rrf_k = 60`）**，能補回純向量常漏掉的精確錯誤碼、識別碼與設定鍵。",
    ),
    "nim-adr-pgvector#4": (
        "ADR-007 標準化採用 **PostgreSQL 16 + `pgvector` HNSW**（`vector_cosine_ops`）作為向量索引。",
        "建置參數標準化為 **`m = 16`**（兼顧圖連通性與約 1.5 倍向量儲存記憶體開銷）與 **`ef_construction = 64`**（高召回率且於 ARM64 節點建置迅速）。",
        "查詢期間設定 **`hnsw.ef_search = 100`**，可在過濾後的子集上維持超過 **95% Recall@10**。",
    ),
    "nim-adr-pgvector#5": (
        "唯有當語料超過 **500 萬個切塊**或持續 QPS 突破 **500 次／秒**時，才重新評估導入獨立向量資料庫（Option A）。",
        "所有檢索皆須在同一 SQL `WHERE` 子句強制執行 `acl_tags && :user_tags`，確保未授權切塊不會進入重排器或 LLM。",
    ),
    # nim-gov-rbac-pii (5 chunks)
    "nim-gov-rbac-pii#0": (
        "Nimbus 所有資料表與文件皆帶有分級標籤與對應 `acl_tags`，包含 **Public（`public`）** 與內部工程（`engineering`、`sre`）。",
        "受限安全（`security`）涵蓋緊急存取與金鑰輪換；受限財務（`finops`、`admin`）涵蓋供應商定價與承諾合約。",
    ),
    "nim-gov-rbac-pii#1": ("個人可識別資訊（PII）嚴禁以明文出現在隔離加密金鑰庫區域之外。",),
    "nim-gov-rbac-pii#2": (
        "直接識別資訊（`email`、`phone`、`national_id`、`tax_id`）於 Bronze 升至 Silver 時以 **HMAC-SHA256** 不可逆權杖替換，保留關聯能力而不外洩個資。",
        "準識別資訊（姓名、地址、IP）於 Silver／Gold 進行粗粒度遮罩（如 IPv4 截斷為 `/24`），且新綱要須經 100% 自動 PII 掃描。",
        "被遺忘權刪除請求必須於 **30 個日曆天（30 calendar days）** 內清除 Bronze、Silver 與 Gold 中的對應權杖。",
    ),
    "nim-gov-rbac-pii#3": (
        "存取控制採取**最小權限**與**預設拒絕**原則：空 `acl_tags` 查詢於倉儲與 RAG 檢索皆回傳零筆資料。",
        "工程師透過效期 **8 小時**的短期 OIDC 權杖取得唯讀 Silver 權限，ACL 過濾（`acl_tags && user_acl_tags`）必須於資料庫層執行。",
        "每季權限審查會自動撤銷超過 **45 天**未使用的角色綁定。",
    ),
    "nim-gov-rbac-pii#4": (
        "所有針對 PII 資料表與受限 RAG 文件的查詢皆會寫入不可變稽核日誌（含 `actor_id`、`role_tags`、`resource_id`、`decision` 與 `timestamp_utc`）。",
        "稽核日誌須於 WORM 物件儲存中保留 **7 年**。",
    ),
    # nim-finops-guardrails (5 chunks)
    "nim-finops-guardrails#0": (
        "Nimbus 針對雲端運算、LLM 推論與物件儲存實施自動化支出防線，防止失控查詢或誤設回填 DAG 耗盡部門月度預算。",
    ),
    "nim-finops-guardrails#1": (
        "團隊月度預算每 15 分鐘追蹤一次：達 **70%** 發送 Slack 告警，達 **85%** 非必要實驗與未排程回填需主管核准。",
        "達 **95%** 時自動將臨時 SQL 並發限制為每人 **2 個查詢**並降級非關鍵 RAG 模型；達 **100%** 硬上限時自動暫停非正式環境叢集。",
    ),
    "nim-finops-guardrails#2": (
        "分析運算池預設 FinOps 查詢防線：單次臨時查詢逾時 **120 秒**、單次掃描上限 **250 GB**、閒置 **10 分鐘**自動暫停。",
        "政策同時強制標註 `cost_center` 成本中心標籤，並禁止跨區域流量外送（`allow_cross_region_egress: false`）。",
    ),
    "nim-finops-guardrails#3": (
        "所有工作負載必須掛載 `cost_center`、`environment` 與 `owner` 標籤；未標註叢集將於 **24 小時**標記、**72 小時**隔離。",
        "RAG 成本控管：每次請求於 **`query_traces`** 記錄 token 與成本，互動對話預設使用低成本模型（`gpt-4o-mini` 或 `gemini-2.0-flash`）。",
        "Corrective RAG 強制限制**最多 1 次查詢改寫重試**，嚴格封頂單題最壞情況的 token 開銷。",
    ),
    "nim-finops-guardrails#4": (
        "物件儲存生命週期規則會於 **3 天**後自動刪除未完成的分段上傳，並將超過 **90 天（90 days）** 的 Bronze 資料降至歸檔層。",
        "連續 **60 天**零讀取的閒置暫存表將進入 **14 天**軟刪除隔離期，之後永久清除。",
    ),
    # nim-api-ratelimit (5 chunks)
    "nim-api-ratelimit#0": (
        "Nimbus API Gateway 使用以 `(tenant_id, route_group)` 為鍵值的分散式 Redis 權杖桶保護下游匯入與查詢服務。",
        "速率限制視窗採連續補充而非整點重置，避免每分鐘初的流量尖峰。",
    ),
    "nim-api-ratelimit#1": (
        "配額等級：`standard` 為 **120 req/min**（突發 **40**、並發 **10**），`pro` 為 **600 req/min**（突發 **150**、並發 **30**），`enterprise` 為 **2,400 req/min**（突發 **500**、並發 **100**）。",
        "寫入端點（`/v1/ingest`、`/v1/backfill`）另共享每租戶 **200 MB/min** 安全上限，保護 Kafka broker 免於過大負載。",
    ),
    "nim-api-ratelimit#2": (
        "**`NIM-ERR-4291`**（租戶限流超額）：回傳 HTTP `429`，客戶端須遵循 `Retry-After` 並從 **500 ms** 起採全抖動指數退避重試（上限 **30 秒**）。",
        "**`NIM-ERR-4292`**（全域匯入飽和）：叢集總流量超過 **25,000 events/sec** 時回傳 HTTP `429`，呼叫端應優先降級非關鍵遙測上傳。",
        "**`NIM-ERR-4018`**：API Token 無效或過期時回傳 HTTP `401 Unauthorized`。",
    ),
    "nim-api-ratelimit#3": (
        "**`NIM-ERR-5302`**（暫時性儲存逾時）：下游物件儲存於 **10 秒**後逾時時回傳 HTTP `503 Service Unavailable`。",
        "限流回應（HTTP `429`）會包含 `Retry-After`、`X-RateLimit-Limit` 與 `X-RateLimit-Remaining` 標頭，並於 JSON 回傳 `NIM-ERR-4291` 錯誤碼。",
    ),
    "nim-api-ratelimit#4": (
        "建議將小型遙測事件批次打包至每請求最多 **500 筆**或 **512 KB**，並避免對 `429` 進行無抖動緊密迴圈重試。",
        "選用寫入驗證使用 `API_TOKEN`，並以常數時間比對（`hmac.compare_digest`）核對憑證。",
    ),
    # nim-pm-2026-09 (5 chunks)
    "nim-pm-2026-09#0": (
        "事故 **`INC-2026-0914`**（Sev-1）發生於 2026-09-14，總持續時間 **47 分鐘（47 minutes）**（14:12–14:59 UTC）。",
        "Silver Airflow 每小時 DAG 逾越 15 分鐘 SLA 達 **32 分鐘**，Gold 遙測匯總延遲 **41 分鐘**，但**零客戶資料遺失**。",
    ),
    "nim-pm-2026-09#1": (
        "14 天回填作業與尖峰寫入並行後，14:12 時 `silver.clickstream_events` 未壓縮 Parquet 小檔突破 **4,200 個（4,200）**，觸發三個無上限壓縮作業同時搶鎖。",
        "14:18 時 Iceberg 樂觀提交衝突重試率飆至 **68%**、Kafka 積壓超過 **120 秒**並伴隨 `NIM-ERR-5302` 逾時；14:31 暫停回填後於 14:46 衝突率降至 **2%** 以下。",
    ),
    "nim-pm-2026-09#2": (
        "`nimbus-silver-ingestor` 以 **12 個副本**消化積壓後，於 **14:59 UTC** 全數每小時 SLA 恢復綠燈並解除事故。",
    ),
    "nim-pm-2026-09#3": (
        "根因一：壓縮排程缺少叢集級並發上限（**`max_concurrent_tasks`** 無限制），導致多個 `rewrite_data_files` 作業互相搶佔同一 Iceberg manifest 表。",
        "根因二：回填 DAG 在共用正式運算池執行而非獨立批次池，將大量小檔直接寫入熱門 Silver 分區。",
    ),
    "nim-pm-2026-09#4": (
        "已為每張 Iceberg 表導入 **`max_concurrent_tasks = 8`** 硬上限與分散式建議鎖（對應 `nim-arch-lakehouse`）。",
        "超過 **30 天（30 days）** 的重播與批次重算改隔離至專用 **`batch-backfill`** 運算池，並新增 **2,000 個小檔**告警 `lakehouse_small_files_high`。",
        "另增設 FinOps 告警：重試造成的物件儲存 PUT 成本超過每日基準 **150%** 時即觸發通知。",
    ),
    # nim-sec-breakglass (4 chunks)
    "nim-sec-breakglass#0": (
        "本手冊僅限具備 **`security`** 或 **`sre`** ACL 標籤的人員存取（受限文件）。",
        "未經授權揭露緊急存取法定人數參數或金鑰輪換路徑將違反 Nimbus Security Standard SS-14。",
    ),
    "nim-sec-breakglass#1": (
        "緊急存取正式環境 KMS 主解密金鑰庫（`kms-prod-vault-01`）需雙人託管法定核准：至少 **2-of-3** 位指定安全保管人獨立核准硬體簽章工單。",
        "單次工作階段最大逾時時間（TTL）嚴格強制為 **45 分鐘（45 minutes）**，延長須重新表決。",
        "每次緊急啟用皆須綁定有效 Sev-1 事故單號，並自動發送稽核通知至 `#sec-breakglass-audit`。",
    ),
    "nim-sec-breakglass#2": (
        "緊急金鑰輪換程序：先凍結受影響環境的自動秘密發放，再於主 HSM 叢集（`hsm-rot-2026`）產生新信封金鑰版本。",
        "須於確認外洩後 **4 小時**內重新封裝 PII 權杖庫的 DEK，並於 **24 小時**內撤銷舊憑證與輪換 `kms-breakglass-recovery` 分片。",
    ),
    "nim-sec-breakglass#3": (
        "每次緊急存取啟用後 **1 個工作天**內，資安工程主管須完成獨立日誌審查，確認指令皆符合宣告的事故範圍，並歸檔至 **7 年**不可變合規帳本。",
    ),
    # nim-finops-contracts (4 chunks)
    "nim-finops-contracts#0": (
        "本文件屬高度機密，僅限 **`finops`** 與 **`admin`** ACL 角色存取，單位費率與供應商承諾條件嚴禁出現於公開回答。",
    ),
    "nim-finops-contracts#1": (
        "主要運算合約（**`VND-CLOUD-2027`**）：年度承諾金額 **$1.8M**，於 **2027-12-31** 前享有 ARM64 隨選執行個體 **34% 折扣**。",
        "物件儲存分級議價費率：熱儲存 **$0.017 / GB-month**，超過 **500 TB** 之冷歸檔儲存 **$0.0038 / GB-month**；代管 Kafka 享 **28% 折扣**。",
    ),
    "nim-finops-contracts#2": (
        "LLM 企業批次摘要方案費率為每百萬輸入 token **$0.12**、每百萬輸出 token **$0.48**（需啟用零資料保留）。",
        "續約議價將於合約到期前 **90 天**（2027-10-01）啟動，財務單位須至少評比兩家具 ARM64 相容性的競爭供應商。",
    ),
    "nim-finops-contracts#3": (
        "部門內部計費（chargeback）：共用 Silver 資料湖倉儲存費率為 **$0.021 / GB-month**（含原始儲存、複寫與壓縮開銷），並附加 **12%** 中央 SRE 平台服務費。",
    ),
    # nim-adr-schema-evolution (6 chunks)
    "nim-adr-schema-evolution#0": (
        "多個上游微服務獨立部署並寫入共用 Kafka Avro topic，過去缺乏協調的破壞性欄位變更曾導致毒丸訊息暴增與每小時 DAG 延遲。",
    ),
    "nim-adr-schema-evolution#1": (
        "Option A（`BACKWARD`）僅比對前一版綱要，當下游重播跨越更早期歷史版本時容易遺漏相容性退步。",
    ),
    "nim-adr-schema-evolution#2": (
        "Option B（`FULL_TRANSITIVE`）同時強制跨所有歷史版本的雙向相容，會阻礙快速演進分析主題的欄位棄用流程。",
    ),
    "nim-adr-schema-evolution#3": (
        "選用 Option C（**`BACKWARD_TRANSITIVE`**）：確保更新後的 Silver 消費者能安全反序列化所有歷史版本的 Bronze 事件。",
        "該策略允許新增含預設值的可空欄位，並於 CI 註冊階段即時攔截破壞性變更。",
    ),
    "nim-adr-schema-evolution#4": (
        "所有正式 Kafka topic 皆強制採用 **`BACKWARD_TRANSITIVE`** 相容性；破壞性註冊會被 CI 以錯誤碼 **`NIM-SCH-4091`** 拒絕。",
        "禁止事項包含：未完成 **14 天（14-day）** 雙寫棄用視窗即刪除必填欄位、縮窄數值型別（如 `long` 轉 `int`），或未建立別名 topic 即更改欄位名稱。",
    ),
    "nim-adr-schema-evolution#5": (
        "棄用流程：先以可空及安全預設值新增替代欄位，並雙寫新舊欄位至少 **14 個日曆天（14 calendar days）**。",
        "確認血緣日誌無下游讀取後才可標記棄用，且須於 Bronze 歸檔讀取器保留歷史欄位定義以支援超過 **30 天**的重播。",
    ),
    # nim-spec-data-quality (5 chunks)
    "nim-spec-data-quality#0": (
        "所有正式 Silver 與 Gold 資料表在批次升級後立即執行自動化資料品質斷言，違規微批次會先導向隔離綱要，避免污染儀表板與 ML 特徵庫。",
    ),
    "nim-spec-data-quality#1": (
        "**`SLO-DQ-01`**（非空鍵空值率）：每小時微批次須 **< 0.5%**；**`SLO-DQ-02`**（參照完整性）：滾動 24 小時須 **>= 99.95%**。",
        "**`SLO-DQ-03`**（資料量異常飄移）：相對 7 日中位數須落於 **±25%** 內；**`SLO-DQ-04`**（新鮮度可用性）：每月 **99.9%**（**43 分鐘／43 minutes** 錯誤預算）。",
    ),
    "nim-spec-data-quality#2": (
        "當 `SLO-DQ-01` 或 `SLO-DQ-02` 違規時，批次會被分流至 **`silver_quarantine.<table_name>`**，Gold 儀表板則維持鎖定先前有效快照。",
        "資料量飄移超過 **±25%**（`SLO-DQ-03`）會暫停該分區自動壓縮；`SLO-DQ-04` 剩餘預算低於 **20%** 時凍結非關鍵實驗管線。",
    ),
    "nim-spec-data-quality#3": (
        "宣告式資料品質政策門檻：空值率上限 **0.5%**、參照完整性下限 **99.95%**、資料量變化上限 **25%**、月新鮮度錯誤預算 **43 分鐘**、隔離綱要為 **`silver_quarantine`**。",
    ),
    "nim-spec-data-quality#4": (
        "**Sev-1 品質違規**：受監管計費表空值率 > **5.0%** 或參照完整性 < **98.0%** 時，立即呼叫 `pager:data-reliability`。",
        "**Sev-2 品質飄移**：單小時 `SLO-DQ-03` 異常或隔離佇列滯留超過 **4 小時**時，於上班時間指派負責人處理。",
    ),
    # nim-runbook-dr-failover (4 chunks)
    "nim-runbook-dr-failover#0": (
        "Nimbus 採主備雙區拓樸：正式主區為 **`us-west-2`**，熱備援區為 **`eu-central-1`**。",
        "**復原時間目標（RTO）** 為 **15 分鐘（15 minutes）**，**復原點目標（RPO）** 為 **5 分鐘（5 minutes）**。",
        "Iceberg 目錄中繼資料每 **60 秒**非同步複寫，PostgreSQL 串流複寫於穩定負載下維持亞秒級 WAL 延遲。",
    ),
    "nim-runbook-dr-failover#1": (
        "提升熱備援區前，必須先於全域 DNS 與物件儲存寫入政策啟用分散式圍籬權杖 **`NIM-DR-FENCE-01`**。",
        "此舉會撤銷受損 `us-west-2` 匯入節點的寫入租約，避免局部網路分割時發生腦裂寫入或 Iceberg manifest 分叉。",
    ),
    "nim-runbook-dr-failover#2": (
        "切換檢核：確認主區連續 **3 個可用區**健康檢查失敗達 **2 分鐘**後，執行 `NIM-DR-FENCE-01` 圍籬並提升 `eu-central-1` 資料庫與目錄備援。",
        "將 API Gateway 全域流量切至 **100% `eu-central-1`** 並監控 **30 分鐘**，記錄實際切換時間是否符合 **15 分鐘** RTO。",
    ),
    "nim-runbook-dr-failover#3": (
        "回切至 `us-west-2` 絕不在同一事故橋接期間自動執行，須待主區通過 **24 小時**合成壓測後排定核准的週末維護視窗處理。",
    ),
    # nim-finops-rag-serving (4 chunks)
    "nim-finops-rag-serving#0": (
        "向量儲存、嵌入刷新與 cross-encoder 重排主導了內部 RAG 助理的單位經濟成本；本指南標準化 Nimbus 服務預算以維持檢索精準度並控制推論費用。",
    ),
    "nim-finops-rag-serving#1": (
        "**Matryoshka 384 維向量**：將 1536 維縮減至 **384 維**，可降低 PostgreSQL HNSW RAM 佔用達 **75%**，同時維持 **>97% Recall@10**。",
        "**SHA-256 `content_hash` 快取**：跳過未變更文件可減少 **82%** 的週期性嵌入 token 支出。",
        "切塊建議維持 **750 字元**搭配 **120 字元重疊**，以控制 prompt context token 與重複膨脹。",
    ),
    "nim-finops-rag-serving#2": (
        "兩階段檢索搭配 **`3x top_k`** 候選池（`top_k = 5` 時約 15 筆）：預設 `heuristic` 重排器額外延遲 **< 2 ms**、成本 **$0.0000**。",
        "`llm` listwise JSON 重排器額外延遲約 **180 ms**、預估成本 **$0.0004 / query**；`none` 模式為 **0 ms** 與 **$0.0000**。",
    ),
    "nim-finops-rag-serving#3": (
        "當 `RERANKER_PROVIDER=llm` 遇 JSON 格式錯誤或逾時時，管線會自動降級至 `heuristic` 重排器避免查詢失敗。",
        "每週監控 **`query_traces`** 的 `estimated_cost_usd`；若團隊 listwise 重排月支出超過 **$150/month** 應切回 `heuristic`，並搭配 `MAX_QUERY_RETRIES=1` 上限。",
    ),
}
