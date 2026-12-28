(() => {
  const IS_STATIC_DEMO = Boolean(window.RAG_FOUNDRY_STATIC_DEMO && window.RAGFoundryDemo);

  const PRESETS = {
    hnsw: {
      query: "Why did ADR-007 select pgvector HNSW instead of IVFFlat, and what m and ef_search values are standardized?",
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
      query: "How did the INC-2026-0914 compaction storm change Iceberg max_concurrent_tasks and lakehouse backfill isolation?",
      acl: ["public"],
      category: "",
      mode: "hybrid_rrf",
    },
    kms_public: {
      query: "What is the quorum approval requirement and maximum session TTL for break-glass KMS vault access?",
      acl: ["public"],
      category: "",
      mode: "hybrid_rrf",
    },
    kms_security: {
      query: "What is the quorum approval requirement and maximum session TTL for break-glass KMS vault access?",
      acl: ["security"],
      category: "",
      mode: "hybrid_rrf",
    },
    unanswerable: {
      query: "How is employee payroll bonus calculation automated inside Snowflake stored procedures?",
      acl: ["public"],
      category: "",
      mode: "hybrid_rrf",
    },
  };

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

  function updateSessionUI() {
    document.getElementById("session-id-badge").textContent = `session: ${conversationId}`;
    const turns = Math.floor(conversationHistory.length / 2);
    document.getElementById("turn-count-badge").textContent = `${turns} turn(s)`;
    const log = document.getElementById("conversation-log");
    clear(log);
    if (!conversationHistory.length) {
      log.classList.add("hidden");
      return;
    }
    log.classList.remove("hidden");
    conversationHistory.forEach((msg) => {
      const prefix = msg.role === "user" ? "You: " : "Assistant: ";
      const snippet = msg.content.length > 260 ? `${msg.content.slice(0, 260)}...` : msg.content;
      log.appendChild(el("div", `chat-msg ${msg.role}`, `${prefix}${snippet}`));
    });
    log.scrollTop = log.scrollHeight;
  }

  function resetSession() {
    conversationId = generateSessionId();
    conversationHistory = [];
    updateSessionUI();
    document.getElementById("query-status").textContent = "Started a new conversation session.";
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

  function initDemoBanner() {
    if (!IS_STATIC_DEMO || document.getElementById("demo-notice")) return;
    const main = document.querySelector("main.container");
    if (!main) return;
    const banner = el("div", "demo-notice");
    banner.id = "demo-notice";
    banner.appendChild(el("strong", "", "Static Demo Mode: "));
    banner.appendChild(
      document.createTextNode(
        "Running an offline browser Mock engine (hybrid RRF, heuristic reranker, ACL isolation, multi-turn rewriting, and simulated SSE) with zero API keys. For live PostgreSQL pgvector HNSW and OpenAI/Gemini providers, run locally via "
      )
    );
    const link = el("a", "", "Docker Compose Quickstart");
    link.href = "https://github.com/karevin07/rag-foundry#quickstart-docker-compose";
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    banner.appendChild(link);
    banner.appendChild(document.createTextNode("."));
    main.insertBefore(banner, main.firstChild);
  }

  async function loadHealth() {
    const container = document.getElementById("health-pills");
    try {
      const data = IS_STATIC_DEMO
        ? await window.RAGFoundryDemo.getHealth()
        : await (await fetch("/health")).json();
      clear(container);
      if (IS_STATIC_DEMO) {
        container.appendChild(el("span", "pill pill-accent", "Static Demo"));
      } else {
        container.appendChild(
          el(
            "span",
            `pill ${data.database_connected ? "pill-ok" : "pill-err"}`,
            data.database_connected ? "DB Connected" : "DB Offline"
          )
        );
      }
      container.appendChild(
        el(
          "span",
          `pill ${data.schema_ready ? "pill-ok" : "pill-warn"}`,
          `${data.document_count} docs / ${data.chunk_count} chunks`
        )
      );
      container.appendChild(el("span", "pill pill-accent", `LLM: ${data.llm_provider}`));
      container.appendChild(el("span", "pill pill-accent", `Embed: ${data.embedding_provider}`));
    } catch {
      clear(container);
      container.appendChild(
        el("span", "pill pill-err", IS_STATIC_DEMO ? "Snapshot Load Failed" : "API Unreachable")
      );
    }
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
    document.getElementById("trace-id-label").textContent = "streaming...";
    document.getElementById("chunk-count-label").textContent = "";
  }

  function renderResult(data) {
    const resultArea = document.getElementById("result-area");
    resultArea.classList.remove("hidden");

    const badges = document.getElementById("answer-badges");
    clear(badges);
    badges.appendChild(
      el(
        "span",
        `pill ${data.abstained ? "pill-warn" : "pill-ok"}`,
        data.abstained ? "Abstained" : "Grounded"
      )
    );
    badges.appendChild(
      el(
        "span",
        `pill ${data.citation_validity >= 1 ? "pill-ok" : "pill-err"}`,
        `Citations ${(data.citation_validity * 100).toFixed(0)}% valid`
      )
    );
    badges.appendChild(el("span", "pill pill-accent", data.retrieval_mode));
    if (data.rerank_enabled) {
      badges.appendChild(el("span", "pill pill-accent", "reranked"));
    }

    const standaloneBanner = document.getElementById("standalone-banner");
    if (data.standalone_query && data.standalone_query !== data.query) {
      standaloneBanner.textContent = `Contextualized standalone query: ${data.standalone_query}`;
      standaloneBanner.classList.remove("hidden");
    } else {
      standaloneBanner.classList.add("hidden");
    }

    const abstentionBanner = document.getElementById("abstention-banner");
    if (data.abstained) {
      abstentionBanner.textContent =
        data.abstention_reason || "Insufficient grounded evidence for the requested ACL scope.";
      abstentionBanner.classList.remove("hidden");
    } else {
      abstentionBanner.classList.add("hidden");
    }

    document.getElementById("answer-body").textContent = data.answer;

    const citeList = document.getElementById("citations-list");
    clear(citeList);
    if (!data.citations.length) {
      citeList.appendChild(
        el(
          "span",
          "muted",
          data.abstained ? "No citations (abstained)." : "No inline citations detected."
        )
      );
    } else {
      data.citations.forEach((cite) => {
        const btn = el(
          "button",
          `cite-btn ${cite.valid ? "" : "invalid"}`,
          `[${cite.citation_id}] ${cite.valid ? "valid" : "unverified"}`
        );
        btn.type = "button";
        btn.addEventListener("click", () => {
          const card = document.querySelector(`[data-citation-id="${CSS.escape(cite.citation_id)}"]`);
          if (card) {
            card.open = true;
            document
              .querySelectorAll("details.chunk-card")
              .forEach((c) => c.classList.remove("highlight"));
            card.classList.add("highlight");
            card.scrollIntoView({ behavior: "smooth", block: "center" });
          }
        });
        citeList.appendChild(btn);
      });
    }

    document.getElementById("trace-id-label").textContent = `trace: ${data.trace_id.slice(0, 8)}`;
    renderNodePath(data.node_path);

    const metricsEl = document.getElementById("telemetry-metrics");
    clear(metricsEl);
    [
      ["Total Latency", `${data.total_latency_ms.toFixed(1)} ms`],
      ["Tokens (In/Out)", `${data.prompt_tokens}/${data.completion_tokens}`],
      ["Est. Cost", `$${data.estimated_cost_usd.toFixed(6)}`],
    ].forEach(([label, value]) => {
      const box = el("div", "metric-box");
      box.appendChild(el("span", "k", label));
      box.appendChild(el("span", "v", value));
      metricsEl.appendChild(box);
    });

    const rewriteBox = document.getElementById("rewrite-box");
    if (data.rewritten_query) {
      rewriteBox.textContent = `Rewritten query (retry ${data.retry_count}): ${data.rewritten_query}`;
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

    document.getElementById("chunk-count-label").textContent = `${data.retrieved_chunks.length} chunk(s)`;
    const chunksList = document.getElementById("chunks-list");
    clear(chunksList);
    if (!data.retrieved_chunks.length) {
      chunksList.appendChild(el("p", "muted", "No chunks matched the active filters and ACL tags."));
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
    renderNodePath(parsed.node_path || []);
    const latBody = document.querySelector("#latency-table tbody");
    const tr = el("tr");
    tr.appendChild(el("td", "mono", parsed.node));
    tr.appendChild(el("td", "mono", Number(parsed.latency_ms || 0).toFixed(2)));
    latBody.appendChild(tr);
    if (parsed.standalone_query && parsed.standalone_query !== payload.query) {
      const sb = document.getElementById("standalone-banner");
      sb.textContent = `Contextualized standalone query: ${parsed.standalone_query}`;
      sb.classList.remove("hidden");
    }
    statusEl.textContent = `Completed node: ${parsed.node}`;
  }

  async function runStreamingQuery(payload, statusEl) {
    prepareStreamingResultView();
    if (IS_STATIC_DEMO) {
      let finalData = null;
      await window.RAGFoundryDemo.runQueryStream(payload, {
        onNodeComplete: (parsed) => handleStreamNodeComplete(parsed, payload, statusEl),
        onAnswerDelta: (parsed) => {
          document.getElementById("answer-body").textContent += parsed.delta || "";
        },
        onFinal: (parsed) => {
          finalData = parsed;
        },
      });
      if (finalData) {
        renderResult(finalData);
        recordConversationTurn(payload.query, finalData.answer);
        statusEl.textContent = `Streamed (local mock) in ${finalData.total_latency_ms.toFixed(1)} ms`;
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
          document.getElementById("answer-body").textContent += parsed.delta || "";
        } else if (eventName === "final") {
          finalData = parsed;
        }
      }
    }

    if (finalData) {
      renderResult(finalData);
      recordConversationTurn(payload.query, finalData.answer);
      const reqId = res.headers.get("X-Request-ID") || "";
      statusEl.textContent = `Streamed in ${finalData.total_latency_ms.toFixed(1)} ms${reqId ? ` (${reqId.slice(0, 8)})` : ""}`;
    }
  }

  async function runQuery(event) {
    event.preventDefault();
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
        ? "Simulating SSE stream locally..."
        : "Opening SSE stream..."
      : "Executing LangGraph workflow...";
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
        statusEl.textContent = `Done in ${data.total_latency_ms.toFixed(1)} ms`;
      }
      loadHealth();
    } catch (err) {
      statusEl.textContent = `Error: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  }

  async function loadCorpus() {
    const body = document.querySelector("#corpus-table tbody");
    clear(body);
    const data = IS_STATIC_DEMO
      ? await window.RAGFoundryDemo.getDocuments()
      : await (await fetch("/api/v1/documents")).json();
    if (!data.documents.length) {
      const tr = el("tr");
      const td = el("td", "muted", "No documents ingested yet.");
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

  async function loadTraces() {
    const body = document.querySelector("#traces-table tbody");
    clear(body);
    const data = IS_STATIC_DEMO
      ? await window.RAGFoundryDemo.getTraces(30)
      : await (await fetch("/api/v1/traces?limit=30")).json();
    if (!data.traces.length) {
      const tr = el("tr");
      const td = el("td", "muted", "No query traces recorded yet.");
      td.colSpan = 11;
      tr.appendChild(td);
      body.appendChild(tr);
      return;
    }
    data.traces.forEach((t) => {
      const tr = el("tr");
      tr.appendChild(el("td", "", t.query.length > 52 ? `${t.query.slice(0, 52)}...` : t.query));
      tr.appendChild(el("td", "mono muted", t.conversation_id || "-"));
      tr.appendChild(el("td", "mono", t.retrieval_mode));
      tr.appendChild(el("td", "mono", t.rerank_enabled ? "on" : "off"));
      tr.appendChild(el("td", "mono", t.acl_tags.join(",")));
      tr.appendChild(el("td", "", t.abstained ? "yes" : "no"));
      tr.appendChild(el("td", "mono", `${(t.citation_validity * 100).toFixed(0)}%`));
      tr.appendChild(el("td", "mono", t.retry_count));
      tr.appendChild(el("td", "mono", t.total_latency_ms.toFixed(1)));
      tr.appendChild(el("td", "mono", `${t.total_tokens} / $${t.estimated_cost_usd.toFixed(5)}`));
      tr.appendChild(el("td", "mono muted", t.node_path.join(" -> ")));
      body.appendChild(tr);
    });
  }

  async function loadEval() {
    const label = document.getElementById("eval-group-label");
    const body = document.querySelector("#eval-table tbody");
    clear(body);
    const data = IS_STATIC_DEMO
      ? await window.RAGFoundryDemo.getEvalLatest()
      : await (await fetch("/api/v1/eval/latest")).json();
    if (!data.runs.length) {
      label.textContent = "No evaluation runs stored yet. Run: rag-foundry eval --compare";
      const tr = el("tr");
      const td = el("td", "muted", "No eval results found.");
      td.colSpan = 10;
      tr.appendChild(td);
      body.appendChild(tr);
      return;
    }
    label.textContent = `Group ${data.run_group_id} | Dataset: ${data.runs[0].dataset_path} (${data.runs[0].dataset_size} cases, top_k=${data.runs[0].top_k})`;
    data.runs.forEach((run) => {
      const tr = el("tr", run.mode === "hybrid_rrf_rerank" ? "eval-best" : "");
      tr.appendChild(el("td", "mono", run.mode));
      tr.appendChild(el("td", "mono", run.rerank_enabled ? "on" : "off"));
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

  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.querySelectorAll("[data-preset]").forEach((chip) => {
    chip.addEventListener("click", () => {
      const preset = PRESETS[chip.dataset.preset];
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
    const btn = document.getElementById("theme-toggle-btn");
    if (btn) btn.textContent = isDark ? "Light mode" : "Dark mode";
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
  initDemoBanner();
  updateSessionUI();
  loadHealth();
})();
