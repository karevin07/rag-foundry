(() => {
  const IS_STATIC_DEMO = Boolean(window.RAG_FOUNDRY_STATIC_DEMO && window.RAGFoundryDemo);

  const PRESETS_BY_LANG = {
    en: {
      hnsw: {
        query:
          "Why did ADR-007 select pgvector HNSW instead of IVFFlat, and what m and ef_search values are standardized?",
        acl: ["public"],
        category: "",
        mode: "hybrid_rrf",
      },
      bronze_turn1: {
        query: "Summarize the Nimbus Bronze layer storage specifications.",
        acl: ["public"],
        category: "",
        mode: "hybrid_rrf",
      },
      bronze_followup: {
        query: "What about its retention window?",
        acl: ["public"],
        category: "",
        mode: "hybrid_rrf",
      },
      multi: {
        query:
          "How did the INC-2026-0914 compaction storm change Iceberg max_concurrent_tasks and lakehouse backfill isolation?",
        acl: ["public"],
        category: "",
        mode: "hybrid_rrf",
      },
      kms_public: {
        query:
          "What is the quorum approval requirement and maximum session TTL for break-glass KMS vault access?",
        acl: ["public"],
        category: "",
        mode: "hybrid_rrf",
      },
      kms_security: {
        query:
          "What is the quorum approval requirement and maximum session TTL for break-glass KMS vault access?",
        acl: ["security"],
        category: "",
        mode: "hybrid_rrf",
      },
      unanswerable: {
        query:
          "How is employee payroll bonus calculation automated inside Snowflake stored procedures?",
        acl: ["public"],
        category: "",
        mode: "hybrid_rrf",
      },
    },
    "zh-TW": {
      hnsw: {
        query:
          "ADR-007 為什麼選擇 pgvector HNSW 而非 IVFFlat？標準化的 m 與 ef_search 參數值是多少？",
        acl: ["public"],
        category: "",
        mode: "hybrid_rrf",
      },
      bronze_turn1: {
        query: "請摘要 Nimbus 青銅層（Bronze）的儲存規格。",
        acl: ["public"],
        category: "",
        mode: "hybrid_rrf",
      },
      bronze_followup: {
        query: "那它的保留期限是幾天？",
        acl: ["public"],
        category: "",
        mode: "hybrid_rrf",
      },
      multi: {
        query:
          "INC-2026-0914 壓縮風暴如何改變 Iceberg 的 max_concurrent_tasks 與湖倉回填隔離規範？",
        acl: ["public"],
        category: "",
        mode: "hybrid_rrf",
      },
      kms_public: {
        query:
          "緊急存取 KMS 金鑰庫需要幾人法定核准？最大工作階段逾時時間（TTL）是多久？",
        acl: ["public"],
        category: "",
        mode: "hybrid_rrf",
      },
      kms_security: {
        query:
          "緊急存取 KMS 金鑰庫需要幾人法定核准？最大工作階段逾時時間（TTL）是多久？",
        acl: ["security"],
        category: "",
        mode: "hybrid_rrf",
      },
      unanswerable: {
        query: "Snowflake 預存程序如何自動計算員工薪資與獎金？",
        acl: ["public"],
        category: "",
        mode: "hybrid_rrf",
      },
    },
  };

  const I18N = {
    en: {
      pageTitle: "RAG Foundry — Technical Documentation Workbench",
      subtitle:
        "pgvector Hybrid Retrieval · Reranking · Multi-Turn LangGraph · SSE Streaming",
      connecting: "Connecting...",
      staticDemo: "Static Demo",
      dbConnected: "DB Connected",
      dbOffline: "DB Offline",
      docsChunks: (d, c) => `${d} docs / ${c} chunks`,
      embedLabel: (p) => `Embed: ${p}`,
      snapshotFailed: "Snapshot Load Failed",
      apiUnreachable: "API Unreachable",
      darkMode: "Dark mode",
      lightMode: "Light mode",
      demoBannerLead: "Static Demo Mode: ",
      demoBannerBody:
        "Running an offline browser Mock engine (hybrid RRF, heuristic reranker, ACL isolation, multi-turn rewriting, cross-lingual zh-TW bridging, and simulated SSE) with zero API keys. For live PostgreSQL pgvector HNSW and OpenAI/Gemini providers, run locally via ",
      demoBannerLink: "Docker Compose Quickstart",
      demoBannerEnd: ".",
      tabs: {
        playground: "Playground",
        corpus: "Corpus Explorer",
        traces: "Query Traces",
        eval: "Evaluation",
      },
      sessionPrefix: "session:",
      turnCount: (n) => `${n} turn(s)`,
      resetSession: "New Session",
      sessionResetMsg: "Started a new conversation session.",
      youPrefix: "You: ",
      assistantPrefix: "Assistant: ",
      presetLabel: "Quick examples:",
      presets: {
        hnsw: "ADR: pgvector HNSW",
        bronze_turn1: "Turn 1: Bronze Layer",
        bronze_followup: "Turn 2: Follow-up Retention",
        multi: "Multi-doc: INC-2026-0914",
        kms_public: "ACL Denied: KMS (public)",
        kms_security: "ACL Allowed: KMS (security)",
        unanswerable: "Abstain: Unanswerable",
      },
      queryInputLabel: "Technical Question (supports multi-turn follow-ups & zh-TW)",
      queryPlaceholder:
        "Ask in English or Traditional Chinese about Nimbus architecture, error codes, SLAs, DR failover, schema evolution, or FinOps guardrails...",
      modeSelectLabel: "Retrieval Mode",
      modes: {
        hybrid_rrf: "hybrid_rrf (pgvector + FTS + RRF)",
        vector_only: "vector_only (pgvector cosine)",
        fts_only: "fts_only (PostgreSQL ts_rank_cd)",
      },
      categorySelectLabel: "Category Filter",
      allCategories: "All categories",
      topkLabel: "Top-K",
      aclLabel: "Caller ACL Tags:",
      rerankLabel: "Enable Reranker",
      streamLabel: "Streaming SSE",
      submitBtn: "Run Corrective RAG",
      openingSse: "Opening SSE stream...",
      simulatingSse: "Simulating SSE stream locally...",
      runningGraph: "Executing LangGraph workflow...",
      completedNode: (n) => `Completed node: ${n}`,
      streamedLocal: (ms) => `Streamed (local mock) in ${ms.toFixed(1)} ms`,
      streamedRemote: (ms, reqId) =>
        `Streamed in ${ms.toFixed(1)} ms${reqId ? ` (${reqId.slice(0, 8)})` : ""}`,
      doneIn: (ms) => `Done in ${ms.toFixed(1)} ms`,
      errorPrefix: "Error: ",
      groundedAnswerTitle: "Grounded Answer",
      groundedBadge: "Grounded",
      abstainedBadge: "Abstained",
      citationsValidBadge: (pct) => `Citations ${pct}% valid`,
      rerankedBadge: "reranked",
      standalonePrefix: "Contextualized standalone query: ",
      defaultAbstainReason: "Insufficient grounded evidence for the requested ACL scope.",
      citationsTitle: "Verified Citations",
      noCitationsAbstained: "No citations (abstained).",
      noCitationsDetected: "No inline citations detected.",
      citeValid: "valid",
      citeInvalid: "unverified",
      traceCardTitle: "LangGraph Trace & Telemetry",
      streamingTrace: "streaming...",
      traceLabel: (id) => `trace: ${id.slice(0, 8)}`,
      totalLatency: "Total Latency",
      tokensInOut: "Tokens (In/Out)",
      estCost: "Est. Cost",
      rewriteLabel: (n, q) => `Rewritten query (retry ${n}): ${q}`,
      stepColNode: "Node Step",
      stepColLatency: "Latency (ms)",
      chunksCardTitle: "Retrieved Evidence Chunks",
      chunkCountLabel: (n) => `${n} chunk(s)`,
      noChunks: "No chunks matched the active filters and ACL tags.",
      corpusCardTitle: "Indexed Corpus",
      tracesCardTitle: "Recent Query Traces",
      evalCardTitle: "Latest Evaluation Comparison",
      refresh: "Refresh",
      corpusHeaders: [
        "Doc ID",
        "Title",
        "Category",
        "ACL Tags",
        "Version",
        "Chunks",
        "Content Hash",
      ],
      corpusEmpty: "No documents ingested yet.",
      tracesHeaders: [
        "Query",
        "Session",
        "Mode",
        "Rerank",
        "ACL",
        "Abstained",
        "Citations",
        "Retries",
        "Latency (ms)",
        "Tokens / Cost",
        "Path",
      ],
      tracesEmpty: "No query traces recorded yet.",
      evalHeaders: [
        "Retrieval Mode",
        "Rerank",
        "Hit@K",
        "Recall@K",
        "MRR",
        "Fact Recall",
        "Citation Validity",
        "Abstention Acc",
        "P50 (ms)",
        "P95 (ms)",
      ],
      evalEmptyBanner: "No evaluation runs stored yet. Run: rag-foundry eval --compare",
      evalEmptyRow: "No eval results found.",
      evalGroupMeta: (group, path, size, k) =>
        `Group ${group} | Dataset: ${path} (${size} cases, top_k=${k})`,
      on: "on",
      off: "off",
      yes: "yes",
      no: "no",
    },
    "zh-TW": {
      pageTitle: "RAG Foundry — 技術文件檢索工作台",
      subtitle:
        "pgvector 混合檢索 · 兩階段重排 · 多輪 LangGraph · SSE 即時串流",
      connecting: "連線中...",
      staticDemo: "靜態示範",
      dbConnected: "資料庫已連線",
      dbOffline: "資料庫離線",
      docsChunks: (d, c) => `${d} 篇文件 / ${c} 個切塊`,
      embedLabel: (p) => `向量: ${p}`,
      snapshotFailed: "示範快照載入失敗",
      apiUnreachable: "無法連線至 API",
      darkMode: "深色模式",
      lightMode: "淺色模式",
      demoBannerLead: "靜態示範模式：",
      demoBannerBody:
        "目前於瀏覽器端執行離線 Mock 引擎（混合 RRF、啟發式重排、ACL 權限隔離、多輪追問重寫、跨語系繁中橋接與模擬 SSE），免裝 Docker、免 API Key。若需真實 PostgreSQL pgvector HNSW 與 OpenAI／Gemini，請透過本機 ",
      demoBannerLink: "Docker Compose 快速啟動",
      demoBannerEnd: "。",
      tabs: {
        playground: "互動測試台",
        corpus: "文件語料庫",
        traces: "查詢軌跡",
        eval: "評測比較",
      },
      sessionPrefix: "工作階段：",
      turnCount: (n) => `${n} 輪對話`,
      resetSession: "重設對話",
      sessionResetMsg: "已建立新的對話工作階段。",
      youPrefix: "你：",
      assistantPrefix: "助理：",
      presetLabel: "快速範例：",
      presets: {
        hnsw: "ADR：pgvector HNSW",
        bronze_turn1: "第 1 輪：青銅層規格",
        bronze_followup: "第 2 輪：追問保留期限",
        multi: "跨文件：INC-2026-0914",
        kms_public: "ACL 拒絕：KMS (public)",
        kms_security: "ACL 放行：KMS (security)",
        unanswerable: "拒答：無解薪資題",
      },
      queryInputLabel: "技術提問（支援繁體中文跨語系檢索與多輪追問）",
      queryPlaceholder:
        "可使用繁體中文或英文提問 Nimbus 架構、錯誤碼、SLA、災難復原、結構演進或 FinOps 成本防線...",
      modeSelectLabel: "檢索模式",
      modes: {
        hybrid_rrf: "hybrid_rrf（pgvector + 全文檢索 + RRF）",
        vector_only: "vector_only（pgvector 餘弦相似度）",
        fts_only: "fts_only（PostgreSQL ts_rank_cd）",
      },
      categorySelectLabel: "文件分類",
      allCategories: "全部分類",
      topkLabel: "Top-K 數量",
      aclLabel: "呼叫者 ACL 標籤：",
      rerankLabel: "啟用重排器",
      streamLabel: "SSE 串流",
      submitBtn: "執行 Corrective RAG",
      openingSse: "正在開啟 SSE 串流...",
      simulatingSse: "正在本機模擬 SSE 串流...",
      runningGraph: "正在執行 LangGraph 工作流...",
      completedNode: (n) => `已完成節點：${n}`,
      streamedLocal: (ms) => `已串流完成（本機 Mock），耗時 ${ms.toFixed(1)} ms`,
      streamedRemote: (ms, reqId) =>
        `已串流完成，耗時 ${ms.toFixed(1)} ms${reqId ? ` (${reqId.slice(0, 8)})` : ""}`,
      doneIn: (ms) => `完成，耗時 ${ms.toFixed(1)} ms`,
      errorPrefix: "錯誤：",
      groundedAnswerTitle: "根據依據生成的回答",
      groundedBadge: "已驗證有據",
      abstainedBadge: "明確拒答",
      citationsValidBadge: (pct) => `引用驗證 ${pct}% 合法`,
      rerankedBadge: "已重排",
      standalonePrefix: "多輪上下文重寫問句：",
      defaultAbstainReason: "在目前的 ACL 權限範圍內找不到足夠依據。",
      citationsTitle: "已驗證引用",
      noCitationsAbstained: "無引用（已明確拒答）。",
      noCitationsDetected: "未偵測到內嵌引用。",
      citeValid: "有效",
      citeInvalid: "未驗證",
      traceCardTitle: "LangGraph 節點軌跡與遙測",
      streamingTrace: "串流中...",
      traceLabel: (id) => `軌跡：${id.slice(0, 8)}`,
      totalLatency: "總延遲",
      tokensInOut: "Tokens（輸入／輸出）",
      estCost: "預估成本",
      rewriteLabel: (n, q) => `檢索改寫問句（重試 ${n}）：${q}`,
      stepColNode: "節點步驟",
      stepColLatency: "耗時 (ms)",
      chunksCardTitle: "檢索證據片段",
      chunkCountLabel: (n) => `${n} 個片段`,
      noChunks: "沒有符合目前篩選條件與 ACL 權限的文件片段。",
      corpusCardTitle: "已索引文件語料庫",
      tracesCardTitle: "近期查詢軌跡",
      evalCardTitle: "最新評測比較結果",
      refresh: "重新整理",
      corpusHeaders: [
        "文件 ID",
        "標題",
        "分類",
        "ACL 標籤",
        "版本",
        "切塊數",
        "內容雜湊",
      ],
      corpusEmpty: "尚未匯入任何文件。",
      tracesHeaders: [
        "查詢",
        "工作階段",
        "模式",
        "重排",
        "ACL",
        "拒答",
        "引用率",
        "重試",
        "延遲 (ms)",
        "Tokens／成本",
        "節點路徑",
      ],
      tracesEmpty: "目前尚無查詢軌跡紀錄。",
      evalHeaders: [
        "檢索模式",
        "重排",
        "Hit@K",
        "Recall@K",
        "MRR",
        "Fact Recall",
        "引用合法率",
        "拒答準確率",
        "P50 (ms)",
        "P95 (ms)",
      ],
      evalEmptyBanner: "尚無評測紀錄，請先執行：rag-foundry eval --compare",
      evalEmptyRow: "查無評測結果。",
      evalGroupMeta: (group, path, size, k) =>
        `群組 ${group} | 資料集：${path}（${size} 題，top_k=${k}）`,
      on: "開啟",
      off: "關閉",
      yes: "是",
      no: "否",
    },
  };

  function normalizeLang(raw) {
    const val = String(raw || "").trim().toLowerCase();
    if (val === "zh-tw" || val === "zh" || val === "zh-hant") return "zh-TW";
    if (val === "en") return "en";
    return null;
  }

  function detectInitialLang() {
    try {
      const params = new URLSearchParams(window.location.search);
      const fromQuery = normalizeLang(params.get("lang"));
      if (fromQuery) return fromQuery;
    } catch {
      // Ignore URL parse errors.
    }
    try {
      const fromStorage = normalizeLang(window.localStorage.getItem("rag-foundry-lang"));
      if (fromStorage) return fromStorage;
    } catch {
      // Ignore storage errors.
    }
    return "en";
  }

  let currentLang = detectInitialLang();
  let lastHealthData = null;
  let lastHealthFailed = false;
  let lastResultData = null;
  let lastCorpusData = null;
  let lastTracesData = null;
  let lastEvalData = null;

  function t() {
    return I18N[currentLang] || I18N.en;
  }

  function generateSessionId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return `conv-${window.crypto.randomUUID().slice(0, 8)}`;
    }
    return `conv-${Date.now().toString(36)}`;
  }

  let conversationId = generateSessionId();
  let conversationHistory = [];

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function setText(selector, value) {
    const node = document.querySelector(selector);
    if (node) node.textContent = value;
  }

  function renderDemoBanner() {
    if (!IS_STATIC_DEMO) return;
    const main = document.querySelector("main.container");
    if (!main) return;
    let banner = document.getElementById("demo-notice");
    if (!banner) {
      banner = el("div", "demo-notice");
      banner.id = "demo-notice";
      main.insertBefore(banner, main.firstChild);
    }
    clear(banner);
    const dict = t();
    banner.appendChild(el("strong", "", dict.demoBannerLead));
    banner.appendChild(document.createTextNode(dict.demoBannerBody));
    const link = el("a", "", dict.demoBannerLink);
    link.href = "https://github.com/karevin07/rag-foundry#quickstart-docker-compose";
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    banner.appendChild(link);
    banner.appendChild(document.createTextNode(dict.demoBannerEnd));
  }

  function renderHealthPills() {
    const container = document.getElementById("health-pills");
    const dict = t();
    clear(container);
    if (lastHealthFailed) {
      container.appendChild(
        el("span", "pill pill-err", IS_STATIC_DEMO ? dict.snapshotFailed : dict.apiUnreachable)
      );
      return;
    }
    if (!lastHealthData) {
      container.appendChild(el("span", "pill pill-muted", dict.connecting));
      return;
    }
    const data = lastHealthData;
    if (IS_STATIC_DEMO) {
      container.appendChild(el("span", "pill pill-accent", dict.staticDemo));
    } else {
      container.appendChild(
        el(
          "span",
          `pill ${data.database_connected ? "pill-ok" : "pill-err"}`,
          data.database_connected ? dict.dbConnected : dict.dbOffline
        )
      );
    }
    container.appendChild(
      el(
        "span",
        `pill ${data.schema_ready ? "pill-ok" : "pill-warn"}`,
        dict.docsChunks(data.document_count, data.chunk_count)
      )
    );
    container.appendChild(el("span", "pill pill-accent", `LLM: ${data.llm_provider}`));
    container.appendChild(
      el("span", "pill pill-accent", dict.embedLabel(data.embedding_provider))
    );
  }

  function applyLanguageUI() {
    const dict = t();
    document.documentElement.lang = currentLang;
    document.title = dict.pageTitle;

    document.querySelectorAll(".lang-btn").forEach((btn) => {
      const active = btn.dataset.lang === currentLang;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });

    setText("#brand-subtitle", dict.subtitle);
    setText('.tab[data-tab="playground"]', dict.tabs.playground);
    setText('.tab[data-tab="corpus"]', dict.tabs.corpus);
    setText('.tab[data-tab="traces"]', dict.tabs.traces);
    setText('.tab[data-tab="eval"]', dict.tabs.eval);
    setText("#reset-session-btn", dict.resetSession);
    setText("#preset-label", dict.presetLabel);
    Object.entries(dict.presets).forEach(([key, label]) => {
      setText(`[data-preset="${key}"]`, label);
    });
    setText("#query-input-label", dict.queryInputLabel);
    const qInput = document.getElementById("query-input");
    if (qInput) qInput.placeholder = dict.queryPlaceholder;
    setText("#mode-select-label", dict.modeSelectLabel);
    Object.entries(dict.modes).forEach(([val, label]) => {
      setText(`#mode-select option[value="${val}"]`, label);
    });
    setText("#category-select-label", dict.categorySelectLabel);
    setText('#category-select option[value=""]', dict.allCategories);
    setText("#topk-input-label", dict.topkLabel);
    setText("#acl-label", dict.aclLabel);
    setText("#rerank-label", dict.rerankLabel);
    setText("#stream-label", dict.streamLabel);
    setText("#submit-btn", dict.submitBtn);

    setText("#grounded-answer-title", dict.groundedAnswerTitle);
    setText("#citations-title", dict.citationsTitle);
    setText("#trace-card-title", dict.traceCardTitle);
    setText("#step-col-node", dict.stepColNode);
    setText("#step-col-latency", dict.stepColLatency);
    setText("#chunks-card-title", dict.chunksCardTitle);

    setText("#corpus-card-title", dict.corpusCardTitle);
    setText("#traces-card-title", dict.tracesCardTitle);
    setText("#eval-card-title", dict.evalCardTitle);
    setText("#refresh-corpus-btn", dict.refresh);
    setText("#refresh-traces-btn", dict.refresh);
    setText("#refresh-eval-btn", dict.refresh);

    document.querySelectorAll("#corpus-table thead th").forEach((th, idx) => {
      if (dict.corpusHeaders[idx]) th.textContent = dict.corpusHeaders[idx];
    });
    document.querySelectorAll("#traces-table thead th").forEach((th, idx) => {
      if (dict.tracesHeaders[idx]) th.textContent = dict.tracesHeaders[idx];
    });
    document.querySelectorAll("#eval-table thead th").forEach((th, idx) => {
      if (dict.evalHeaders[idx]) th.textContent = dict.evalHeaders[idx];
    });

    const isDark = document.documentElement.dataset.theme === "dark";
    const themeBtn = document.getElementById("theme-toggle-btn");
    if (themeBtn) themeBtn.textContent = isDark ? dict.lightMode : dict.darkMode;

    renderDemoBanner();
    renderHealthPills();
    updateSessionUI();
    if (lastResultData) renderResult(lastResultData);
    if (lastCorpusData) renderCorpus(lastCorpusData);
    if (lastTracesData) renderTraces(lastTracesData);
    if (lastEvalData) renderEval(lastEvalData);
  }

  function setLanguage(lang) {
    const normalized = normalizeLang(lang) || "en";
    currentLang = normalized;
    try {
      window.localStorage.setItem("rag-foundry-lang", normalized);
    } catch {
      // Ignore storage errors.
    }
    try {
      const url = new URL(window.location.href);
      url.searchParams.set("lang", normalized);
      window.history.replaceState({}, "", url.toString());
    } catch {
      // Ignore history errors.
    }
    applyLanguageUI();
  }

  const INLINE_TOKEN_RE = /(\*\*[^*]+\*\*|`[^`]+`|\[[a-zA-Z0-9][a-zA-Z0-9._-]*#\d+\])/g;

  function focusChunkByCitationId(citationId) {
    const card = document.querySelector(`[data-citation-id="${CSS.escape(citationId)}"]`);
    if (card) {
      card.open = true;
      document
        .querySelectorAll("details.chunk-card")
        .forEach((c) => c.classList.remove("highlight"));
      card.classList.add("highlight");
      card.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  function stripInlineMarkdown(text) {
    return String(text || "")
      .replace(/\*\*/g, "")
      .replace(/`/g, "")
      .replace(/\s+/g, " ")
      .trim();
  }

  function appendInlineMarkdown(parent, text, options = {}) {
    const { clickableCitations = true, validCitationSet = null, allowBold = true } = options;
    const raw = String(text || "");
    const pattern = new RegExp(INLINE_TOKEN_RE.source, "g");
    let lastIdx = 0;
    let match;
    while ((match = pattern.exec(raw)) !== null) {
      if (match.index > lastIdx) {
        parent.appendChild(document.createTextNode(raw.slice(lastIdx, match.index)));
      }
      const token = match[0];
      if (allowBold && token.startsWith("**") && token.endsWith("**") && token.length > 4) {
        const strong = el("strong");
        appendInlineMarkdown(strong, token.slice(2, -2), {
          clickableCitations,
          validCitationSet,
          allowBold: false,
        });
        parent.appendChild(strong);
      } else if (token.startsWith("`") && token.endsWith("`") && token.length > 2) {
        parent.appendChild(el("code", "", token.slice(1, -1)));
      } else if (token.startsWith("[") && token.endsWith("]")) {
        const cid = token.slice(1, -1);
        const isValid = validCitationSet ? validCitationSet.has(cid) : true;
        const btn = el("button", `inline-cite${isValid ? "" : " invalid"}`, cid);
        btn.type = "button";
        if (clickableCitations) {
          btn.addEventListener("click", () => focusChunkByCitationId(cid));
        } else {
          btn.disabled = true;
        }
        parent.appendChild(btn);
      } else {
        parent.appendChild(document.createTextNode(token));
      }
      lastIdx = match.index + token.length;
    }
    if (lastIdx < raw.length) {
      parent.appendChild(document.createTextNode(raw.slice(lastIdx)));
    }
  }

  function renderAnswerMarkdown(container, rawText, options = {}) {
    clear(container);
    const lines = String(rawText || "").split(/\r?\n/);
    let currentList = null;
    let hasLead = false;

    lines.forEach((line) => {
      const trimmed = line.trim();
      if (!trimmed) {
        currentList = null;
        return;
      }
      if (/^[-*]\s+/.test(trimmed)) {
        if (!currentList) {
          currentList = el("ul", "answer-list");
          container.appendChild(currentList);
        }
        const li = el("li");
        appendInlineMarkdown(li, trimmed.replace(/^[-*]\s+/, ""), options);
        currentList.appendChild(li);
      } else {
        currentList = null;
        const p = el("p", hasLead ? "answer-para" : "answer-lead");
        hasLead = true;
        appendInlineMarkdown(p, trimmed, options);
        container.appendChild(p);
      }
    });
  }

  function updateSessionUI() {
    const dict = t();
    document.getElementById("session-id-badge").textContent =
      `${dict.sessionPrefix} ${conversationId}`;
    const turns = Math.floor(conversationHistory.length / 2);
    document.getElementById("turn-count-badge").textContent = dict.turnCount(turns);
    const log = document.getElementById("conversation-log");
    clear(log);
    if (!conversationHistory.length) {
      log.classList.add("hidden");
      return;
    }
    log.classList.remove("hidden");
    conversationHistory.forEach((msg) => {
      const prefix = msg.role === "user" ? dict.youPrefix : dict.assistantPrefix;
      const cleanContent = stripInlineMarkdown(msg.content);
      const snippet = cleanContent.length > 260 ? `${cleanContent.slice(0, 260)}...` : cleanContent;
      log.appendChild(el("div", `chat-msg ${msg.role}`, `${prefix}${snippet}`));
    });
    log.scrollTop = log.scrollHeight;
  }

  function resetSession() {
    conversationId = generateSessionId();
    conversationHistory = [];
    updateSessionUI();
    document.getElementById("query-status").textContent = t().sessionResetMsg;
  }

  function switchTab(tabName) {
    document.querySelectorAll(".tab").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
    if (tabName === "corpus") loadCorpus();
    if (tabName === "traces") loadTraces();
    if (tabName === "eval") loadEval();
  }

  async function loadHealth() {
    try {
      const data = IS_STATIC_DEMO
        ? await window.RAGFoundryDemo.getHealth()
        : await (await fetch("/health")).json();
      lastHealthData = data;
      lastHealthFailed = false;
    } catch {
      lastHealthData = null;
      lastHealthFailed = true;
    }
    renderHealthPills();
  }

  function setAclCheckboxes(tags) {
    const wanted = new Set(tags);
    document.querySelectorAll('input[name="acl"]').forEach((box) => {
      box.checked = wanted.has(box.value);
    });
  }

  function getSelectedAcl() {
    return Array.from(document.querySelectorAll('input[name="acl"]:checked')).map(
      (box) => box.value
    );
  }

  function renderNodePath(pathList) {
    const pathEl = document.getElementById("node-path");
    clear(pathEl);
    pathList.forEach((step, idx) => {
      let cls = "node-pill";
      if (step === "rewrite_query") cls += " retry";
      if (step === "abstain") cls += " abstain";
      if (step === "generate_cited_answer") cls += " answer";
      if (step === "rerank_evidence") cls += " rerank";
      pathEl.appendChild(el("span", cls, step));
      if (idx < pathList.length - 1) {
        pathEl.appendChild(el("span", "muted", "->"));
      }
    });
  }

  function prepareStreamingResultView() {
    const dict = t();
    document.getElementById("result-area").classList.remove("hidden");
    clear(document.getElementById("answer-badges"));
    clear(document.getElementById("citations-list"));
    clear(document.getElementById("node-path"));
    clear(document.getElementById("telemetry-metrics"));
    clear(document.querySelector("#latency-table tbody"));
    clear(document.getElementById("chunks-list"));
    document.getElementById("abstention-banner").classList.add("hidden");
    document.getElementById("standalone-banner").classList.add("hidden");
    document.getElementById("rewrite-box").classList.add("hidden");
    document.getElementById("answer-body").textContent = "";
    document.getElementById("trace-id-label").textContent = dict.streamingTrace;
    document.getElementById("chunk-count-label").textContent = "";
  }

  function renderResult(data) {
    lastResultData = data;
    const dict = t();
    const resultArea = document.getElementById("result-area");
    resultArea.classList.remove("hidden");

    const badges = document.getElementById("answer-badges");
    clear(badges);
    badges.appendChild(
      el(
        "span",
        `pill ${data.abstained ? "pill-warn" : "pill-ok"}`,
        data.abstained ? dict.abstainedBadge : dict.groundedBadge
      )
    );
    badges.appendChild(
      el(
        "span",
        `pill ${data.citation_validity >= 1 ? "pill-ok" : "pill-err"}`,
        dict.citationsValidBadge((data.citation_validity * 100).toFixed(0))
      )
    );
    badges.appendChild(el("span", "pill pill-accent", data.retrieval_mode));
    if (data.rerank_enabled) {
      badges.appendChild(el("span", "pill pill-accent", dict.rerankedBadge));
    }

    const standaloneBanner = document.getElementById("standalone-banner");
    if (data.standalone_query && data.standalone_query !== data.query) {
      standaloneBanner.textContent = `${dict.standalonePrefix}${data.standalone_query}`;
      standaloneBanner.classList.remove("hidden");
    } else {
      standaloneBanner.classList.add("hidden");
    }

    const abstentionBanner = document.getElementById("abstention-banner");
    if (data.abstained) {
      abstentionBanner.textContent = data.abstention_reason || dict.defaultAbstainReason;
      abstentionBanner.classList.remove("hidden");
    } else {
      abstentionBanner.classList.add("hidden");
    }

    const validCitationSet = new Set(
      (data.citations || []).filter((cite) => cite.valid).map((cite) => cite.citation_id)
    );
    renderAnswerMarkdown(document.getElementById("answer-body"), data.answer, {
      clickableCitations: true,
      validCitationSet,
    });

    const citeList = document.getElementById("citations-list");
    clear(citeList);
    if (!data.citations.length) {
      citeList.appendChild(
        el("span", "muted", data.abstained ? dict.noCitationsAbstained : dict.noCitationsDetected)
      );
    } else {
      data.citations.forEach((cite) => {
        const btn = el(
          "button",
          `cite-btn ${cite.valid ? "" : "invalid"}`,
          `[${cite.citation_id}] ${cite.valid ? dict.citeValid : dict.citeInvalid}`
        );
        btn.type = "button";
        btn.addEventListener("click", () => focusChunkByCitationId(cite.citation_id));
        citeList.appendChild(btn);
      });
    }

    document.getElementById("trace-id-label").textContent = dict.traceLabel(data.trace_id);
    renderNodePath(data.node_path);

    const metricsEl = document.getElementById("telemetry-metrics");
    clear(metricsEl);
    [
      [dict.totalLatency, `${data.total_latency_ms.toFixed(1)} ms`],
      [dict.tokensInOut, `${data.prompt_tokens}/${data.completion_tokens}`],
      [dict.estCost, `$${data.estimated_cost_usd.toFixed(6)}`],
    ].forEach(([label, value]) => {
      const box = el("div", "metric-box");
      box.appendChild(el("span", "k", label));
      box.appendChild(el("span", "v", value));
      metricsEl.appendChild(box);
    });

    const rewriteBox = document.getElementById("rewrite-box");
    if (data.rewritten_query) {
      rewriteBox.textContent = dict.rewriteLabel(data.retry_count, data.rewritten_query);
      rewriteBox.classList.remove("hidden");
    } else {
      rewriteBox.classList.add("hidden");
    }

    const latBody = document.querySelector("#latency-table tbody");
    clear(latBody);
    Object.entries(data.step_latencies_ms).forEach(([step, ms]) => {
      const tr = el("tr");
      tr.appendChild(el("td", "mono", step));
      tr.appendChild(el("td", "mono", Number(ms).toFixed(2)));
      latBody.appendChild(tr);
    });

    document.getElementById("chunk-count-label").textContent = dict.chunkCountLabel(
      data.retrieved_chunks.length
    );
    const chunksList = document.getElementById("chunks-list");
    clear(chunksList);
    if (!data.retrieved_chunks.length) {
      chunksList.appendChild(el("p", "muted", dict.noChunks));
      return;
    }

    data.retrieved_chunks.forEach((chunk, index) => {
      const details = el("details", "chunk-card");
      details.dataset.citationId = chunk.citation_id;
      if (index === 0) details.open = true;

      const summary = el("summary");
      const left = el("span");
      left.appendChild(el("strong", "mono", `[${chunk.citation_id}] `));
      left.appendChild(el("span", "", `${chunk.section_path} (${chunk.category})`));
      const right = el(
        "span",
        "chunk-scores",
        `vec=${chunk.vector_score.toFixed(4)} fts=${chunk.fts_score.toFixed(4)} rrf=${chunk.rrf_score.toFixed(4)} rerank=${Number(chunk.rerank_score || 0).toFixed(4)} | acl=[${chunk.acl_tags.join(",")}]`
      );
      summary.appendChild(left);
      summary.appendChild(right);
      details.appendChild(summary);
      details.appendChild(el("div", "chunk-content", chunk.content));
      chunksList.appendChild(details);
    });
  }

  function recordConversationTurn(userQuery, assistantAnswer) {
    conversationHistory.push({ role: "user", content: userQuery });
    conversationHistory.push({ role: "assistant", content: assistantAnswer });
    updateSessionUI();
  }

  function handleStreamNodeComplete(parsed, payload, statusEl) {
    const dict = t();
    renderNodePath(parsed.node_path || []);
    const latBody = document.querySelector("#latency-table tbody");
    const tr = el("tr");
    tr.appendChild(el("td", "mono", parsed.node));
    tr.appendChild(el("td", "mono", Number(parsed.latency_ms || 0).toFixed(2)));
    latBody.appendChild(tr);
    if (parsed.standalone_query && parsed.standalone_query !== payload.query) {
      const sb = document.getElementById("standalone-banner");
      sb.textContent = `${dict.standalonePrefix}${parsed.standalone_query}`;
      sb.classList.remove("hidden");
    }
    statusEl.textContent = dict.completedNode(parsed.node);
  }

  async function runStreamingQuery(payload, statusEl) {
    const dict = t();
    prepareStreamingResultView();
    const answerBody = document.getElementById("answer-body");
    let streamedAnswerText = "";
    if (IS_STATIC_DEMO) {
      let finalData = null;
      await window.RAGFoundryDemo.runQueryStream(payload, {
        onNodeComplete: (parsed) => handleStreamNodeComplete(parsed, payload, statusEl),
        onAnswerDelta: (parsed) => {
          streamedAnswerText += parsed.delta || "";
          renderAnswerMarkdown(answerBody, streamedAnswerText, {
            clickableCitations: false,
          });
        },
        onFinal: (parsed) => {
          finalData = parsed;
        },
      });
      if (finalData) {
        renderResult(finalData);
        recordConversationTurn(payload.query, finalData.answer);
        statusEl.textContent = dict.streamedLocal(finalData.total_latency_ms);
      }
      return;
    }

    const res = await fetch("/api/v1/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok || !res.body) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || "Streaming query failed");
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finalData = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let sepIndex;
      while ((sepIndex = buffer.indexOf("\n\n")) !== -1) {
        const rawBlock = buffer.slice(0, sepIndex).trim();
        buffer = buffer.slice(sepIndex + 2);
        if (!rawBlock) continue;

        let eventName = "message";
        let dataLine = "";
        rawBlock.split("\n").forEach((line) => {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLine += line.slice(5).trim();
        });
        if (!dataLine) continue;

        const parsed = JSON.parse(dataLine);
        if (eventName === "node_complete") {
          handleStreamNodeComplete(parsed, payload, statusEl);
        } else if (eventName === "answer_delta") {
          streamedAnswerText += parsed.delta || "";
          renderAnswerMarkdown(answerBody, streamedAnswerText, {
            clickableCitations: false,
          });
        } else if (eventName === "final") {
          finalData = parsed;
        }
      }
    }

    if (finalData) {
      renderResult(finalData);
      recordConversationTurn(payload.query, finalData.answer);
      const reqId = res.headers.get("X-Request-ID") || "";
      statusEl.textContent = dict.streamedRemote(finalData.total_latency_ms, reqId);
    }
  }

  async function runQuery(event) {
    event.preventDefault();
    const dict = t();
    const btn = document.getElementById("submit-btn");
    const statusEl = document.getElementById("query-status");
    const queryText = document.getElementById("query-input").value.trim();
    if (!queryText) return;

    const payload = {
      query: queryText,
      mode: document.getElementById("mode-select").value,
      category: document.getElementById("category-select").value || null,
      acl_tags: getSelectedAcl(),
      top_k: Number(document.getElementById("topk-input").value || 5),
      conversation_id: conversationId,
      enable_rerank: document.getElementById("rerank-toggle").checked,
    };
    const useStream = document.getElementById("stream-toggle").checked;

    btn.disabled = true;
    statusEl.textContent = useStream
      ? IS_STATIC_DEMO
        ? dict.simulatingSse
        : dict.openingSse
      : dict.runningGraph;
    try {
      if (useStream) {
        await runStreamingQuery(payload, statusEl);
      } else {
        let data;
        if (IS_STATIC_DEMO) {
          data = await window.RAGFoundryDemo.runQuery(payload);
        } else {
          const res = await fetch("/api/v1/query", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          if (!res.ok) {
            const err = await res.json().catch(() => ({ detail: res.statusText }));
            throw new Error(err.detail || "Query failed");
          }
          data = await res.json();
        }
        renderResult(data);
        recordConversationTurn(payload.query, data.answer);
        statusEl.textContent = dict.doneIn(data.total_latency_ms);
      }
      loadHealth();
    } catch (err) {
      statusEl.textContent = `${dict.errorPrefix}${err.message}`;
    } finally {
      btn.disabled = false;
    }
  }

  function renderCorpus(data) {
    lastCorpusData = data;
    const dict = t();
    const body = document.querySelector("#corpus-table tbody");
    clear(body);
    if (!data.documents.length) {
      const tr = el("tr");
      const td = el("td", "muted", dict.corpusEmpty);
      td.colSpan = 7;
      tr.appendChild(td);
      body.appendChild(tr);
      return;
    }
    data.documents.forEach((doc) => {
      const tr = el("tr");
      tr.appendChild(el("td", "mono", doc.doc_id));
      tr.appendChild(el("td", "", doc.title));
      tr.appendChild(el("td", "mono", doc.category));
      tr.appendChild(el("td", "mono", doc.acl_tags.join(", ")));
      tr.appendChild(el("td", "mono", `v${doc.version}`));
      tr.appendChild(el("td", "mono", doc.chunk_count));
      tr.appendChild(el("td", "mono muted", doc.content_hash.slice(0, 12)));
      body.appendChild(tr);
    });
  }

  async function loadCorpus() {
    const data = IS_STATIC_DEMO
      ? await window.RAGFoundryDemo.getDocuments()
      : await (await fetch("/api/v1/documents")).json();
    renderCorpus(data);
  }

  function renderTraces(data) {
    lastTracesData = data;
    const dict = t();
    const body = document.querySelector("#traces-table tbody");
    clear(body);
    if (!data.traces.length) {
      const tr = el("tr");
      const td = el("td", "muted", dict.tracesEmpty);
      td.colSpan = 11;
      tr.appendChild(td);
      body.appendChild(tr);
      return;
    }
    data.traces.forEach((trace) => {
      const tr = el("tr");
      tr.appendChild(
        el("td", "", trace.query.length > 52 ? `${trace.query.slice(0, 52)}...` : trace.query)
      );
      tr.appendChild(el("td", "mono muted", trace.conversation_id || "-"));
      tr.appendChild(el("td", "mono", trace.retrieval_mode));
      tr.appendChild(el("td", "mono", trace.rerank_enabled ? dict.on : dict.off));
      tr.appendChild(el("td", "mono", trace.acl_tags.join(",")));
      tr.appendChild(el("td", "", trace.abstained ? dict.yes : dict.no));
      tr.appendChild(el("td", "mono", `${(trace.citation_validity * 100).toFixed(0)}%`));
      tr.appendChild(el("td", "mono", trace.retry_count));
      tr.appendChild(el("td", "mono", trace.total_latency_ms.toFixed(1)));
      tr.appendChild(
        el("td", "mono", `${trace.total_tokens} / $${trace.estimated_cost_usd.toFixed(5)}`)
      );
      tr.appendChild(el("td", "mono muted", trace.node_path.join(" -> ")));
      body.appendChild(tr);
    });
  }

  async function loadTraces() {
    const data = IS_STATIC_DEMO
      ? await window.RAGFoundryDemo.getTraces(30)
      : await (await fetch("/api/v1/traces?limit=30")).json();
    renderTraces(data);
  }

  function renderEval(data) {
    lastEvalData = data;
    const dict = t();
    const label = document.getElementById("eval-group-label");
    const body = document.querySelector("#eval-table tbody");
    clear(body);
    if (!data.runs.length) {
      label.textContent = dict.evalEmptyBanner;
      const tr = el("tr");
      const td = el("td", "muted", dict.evalEmptyRow);
      td.colSpan = 10;
      tr.appendChild(td);
      body.appendChild(tr);
      return;
    }
    label.textContent = dict.evalGroupMeta(
      data.run_group_id,
      data.runs[0].dataset_path,
      data.runs[0].dataset_size,
      data.runs[0].top_k
    );
    data.runs.forEach((run) => {
      const tr = el("tr", run.mode === "hybrid_rrf_rerank" ? "eval-best" : "");
      tr.appendChild(el("td", "mono", run.mode));
      tr.appendChild(el("td", "mono", run.rerank_enabled ? dict.on : dict.off));
      tr.appendChild(el("td", "mono", run.hit_at_k.toFixed(4)));
      tr.appendChild(el("td", "mono", run.recall_at_k.toFixed(4)));
      tr.appendChild(el("td", "mono", run.mrr.toFixed(4)));
      tr.appendChild(el("td", "mono", Number(run.fact_recall || 0).toFixed(4)));
      tr.appendChild(el("td", "mono", run.citation_validity.toFixed(4)));
      tr.appendChild(el("td", "mono", run.abstention_accuracy.toFixed(4)));
      tr.appendChild(el("td", "mono", run.p50_latency_ms.toFixed(2)));
      tr.appendChild(el("td", "mono", run.p95_latency_ms.toFixed(2)));
      body.appendChild(tr);
    });
  }

  async function loadEval() {
    const data = IS_STATIC_DEMO
      ? await window.RAGFoundryDemo.getEvalLatest()
      : await (await fetch("/api/v1/eval/latest")).json();
    renderEval(data);
  }

  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.addEventListener("click", () => setLanguage(btn.dataset.lang));
  });

  document.querySelectorAll("[data-preset]").forEach((chip) => {
    chip.addEventListener("click", () => {
      const presets = PRESETS_BY_LANG[currentLang] || PRESETS_BY_LANG.en;
      const preset = presets[chip.dataset.preset];
      if (!preset) return;
      document.getElementById("query-input").value = preset.query;
      document.getElementById("mode-select").value = preset.mode;
      document.getElementById("category-select").value = preset.category;
      setAclCheckboxes(preset.acl);
    });
  });

  document.getElementById("reset-session-btn").addEventListener("click", resetSession);
  document.getElementById("query-form").addEventListener("submit", runQuery);
  document.getElementById("refresh-corpus-btn").addEventListener("click", loadCorpus);
  document.getElementById("refresh-traces-btn").addEventListener("click", loadTraces);
  document.getElementById("refresh-eval-btn").addEventListener("click", loadEval);

  function applyTheme(theme) {
    const isDark = theme === "dark";
    if (isDark) {
      document.documentElement.dataset.theme = "dark";
    } else {
      delete document.documentElement.dataset.theme;
    }
    const dict = t();
    const btn = document.getElementById("theme-toggle-btn");
    if (btn) btn.textContent = isDark ? dict.lightMode : dict.darkMode;
  }

  function initTheme() {
    let saved = "light";
    try {
      if (window.localStorage.getItem("rag-foundry-theme") === "dark") {
        saved = "dark";
      }
    } catch {
      saved = "light";
    }
    applyTheme(saved);
  }

  document.getElementById("theme-toggle-btn").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(next);
    try {
      window.localStorage.setItem("rag-foundry-theme", next);
    } catch {
      // Ignore storage errors in restricted contexts.
    }
  });

  initTheme();
  applyLanguageUI();
  loadHealth();
})();
