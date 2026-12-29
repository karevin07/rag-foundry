(() => {
  const SNAPSHOT_URL = "./demo-data/snapshot.json";
  const TOKEN_RE = /[a-zA-Z0-9]+/g;
  const CJK_RE = /[\u4e00-\u9fff]/;
  const IDENTIFIER_RE = /\b[A-Z]{2,}(?:-[A-Z0-9]+)+\b/g;
  const CONFIG_KEY_RE = /\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b/g;
  const CITATION_RE = /\[([a-zA-Z0-9][a-zA-Z0-9._-]*#\d+)\]/g;
  const SENTENCE_SPLIT_RE = /(?<=[.!?])\s+|\n+/;
  const FACT_SIGNAL_RE = /(?:\d|%|\$=|=\s*\S|\$[0-9]|[A-Z]{2,}-[A-Z0-9]+|[a-z]+_[a-z]+)/;
  const NUMERIC_FACT_RE = /(?:\d+|%|\$=|=\s*\S|\$[0-9])/;
  const SECTION_LINE_RE = /^Section:\s*(.*)$/i;
  const FOLLOWUP_PRONOUN_RE = /\b(?:it|its|that|this|they|their|them|those|same|there)\b/i;
  const FOLLOWUP_PHRASE_RE =
    /^\s*(?:what about|how about|and what|and how|does that|does it|is it|also|why is that)\b/i;

  let snapshotPromise = null;
  let state = null;
  const conversationStore = new Map();

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function uuid() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    return `demo-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
  }

  function stemToken(token) {
    const tok = token.toLowerCase();
    if (tok.length <= 3 || /^\d+$/.test(tok)) return tok;
    if (tok.endsWith("ization") && tok.length > 8) return `${tok.slice(0, -7)}ize`;
    if (tok.endsWith("ation") && tok.length > 6) return `${tok.slice(0, -5)}e`;
    if (tok.endsWith("ment") && tok.length > 6) return tok.slice(0, -4);
    if (tok.endsWith("ing") && tok.length > 5) {
      let base = tok.slice(0, -3);
      if (base.length >= 3 && base[base.length - 1] === base[base.length - 2]) {
        base = base.slice(0, -1);
      }
      return base;
    }
    if (tok.endsWith("ies") && tok.length > 4) return `${tok.slice(0, -3)}y`;
    if (tok.endsWith("ed") && tok.length > 4) {
      let base = tok.slice(0, -2);
      if (base.length >= 3 && base[base.length - 1] === base[base.length - 2]) {
        base = base.slice(0, -1);
      }
      return base;
    }
    if (tok.endsWith("es") && tok.length > 4) return tok.slice(0, -2);
    if (tok.endsWith("s") && !tok.endsWith("ss") && tok.length > 3) return tok.slice(0, -1);
    return tok;
  }

  function containsCjk(text) {
    return CJK_RE.test(String(text || ""));
  }

  function extractAsciiTokens(text) {
    const matches = String(text || "").match(TOKEN_RE);
    return matches ? matches.map((m) => m.toLowerCase()) : [];
  }

  function extractRawTokens(text) {
    const ascii = extractAsciiTokens(text);
    if (state && state.lex && typeof state.lex.extractZhBridgeTokens === "function") {
      const zh = state.lex.extractZhBridgeTokens(text);
      if (zh.length) return ascii.concat(zh);
    }
    return ascii;
  }

  function extractIdentifiers(text) {
    const matches = String(text || "").match(IDENTIFIER_RE);
    return matches ? matches.map((m) => m.toUpperCase()) : [];
  }

  function extractConfigKeys(text) {
    const matches = String(text || "").match(CONFIG_KEY_RE);
    if (!matches) return [];
    return Array.from(new Set(matches.map((m) => m.toLowerCase())));
  }

  function extractBigrams(tokens) {
    const out = new Set();
    for (let i = 0; i < tokens.length - 1; i += 1) {
      out.add(`${tokens[i]} ${tokens[i + 1]}`);
    }
    return out;
  }

  function buildSparseVector(termCounts, concepts) {
    const vec = new Map();
    const add = (key, weight) => {
      vec.set(key, (vec.get(key) || 0) + weight);
    };

    Object.entries(termCounts).forEach(([stem, count]) => {
      const tfWeight = (1.0 + Math.log(count)) * 2.0;
      add(`tok:${stem}`, tfWeight);
      if (stem.length >= 4) {
        for (let i = 0; i <= stem.length - 3; i += 1) {
          add(`c3:${stem.slice(i, i + 3)}`, 0.6);
        }
      }
    });

    concepts.forEach((concept) => {
      add(`cpt:${concept}`, 1.8);
    });

    let normSq = 0;
    vec.forEach((val) => {
      normSq += val * val;
    });
    const norm = Math.sqrt(normSq);
    if (norm > 0) {
      vec.forEach((val, key) => {
        vec.set(key, val / norm);
      });
    }
    return vec;
  }

  function cosineSparse(vecA, vecB) {
    if (!vecA.size || !vecB.size) return 0;
    const [smaller, larger] = vecA.size <= vecB.size ? [vecA, vecB] : [vecB, vecA];
    let dot = 0;
    smaller.forEach((val, key) => {
      const other = larger.get(key);
      if (other !== undefined) dot += val * other;
    });
    return Math.max(0, dot);
  }

  function makeLexiconHelpers(lexicon) {
    const stopwords = new Set(lexicon.stopwords || []);
    const brandNoise = new Set(lexicon.brand_noise_words || []);
    const conceptGroups = lexicon.concept_groups || {};
    const zhTermBridges = lexicon.zh_term_bridges || {};
    const zhBridgeKeysDesc = Object.keys(zhTermBridges).sort((a, b) => b.length - a.length);
    const zhFollowupPrefixes = lexicon.zh_followup_prefixes || [];
    const zhFollowupPronouns = lexicon.zh_followup_pronouns || [];
    const tokenToConcept = new Map();

    Object.entries(conceptGroups).forEach(([concept, words]) => {
      words.forEach((word) => {
        tokenToConcept.set(word, concept);
      });
    });

    function extractZhBridgeTokens(text) {
      const raw = String(text || "");
      if (!containsCjk(raw) || !zhBridgeKeysDesc.length) return [];
      let remaining = raw;
      const bridged = [];
      for (const zhTerm of zhBridgeKeysDesc) {
        if (remaining.includes(zhTerm)) {
          const mapped = zhTermBridges[zhTerm] || [];
          mapped.forEach((tok) => bridged.push(tok));
          remaining = remaining.split(zhTerm).join(" ".repeat(zhTerm.length));
        }
      }
      return bridged;
    }

    function tokensFromText(text) {
      const ascii = extractAsciiTokens(text);
      const zh = extractZhBridgeTokens(text);
      return zh.length ? ascii.concat(zh) : ascii;
    }

    function extractSalientTokens(text, dropBrandNoise = false) {
      const out = [];
      tokensFromText(text).forEach((raw) => {
        if (raw.length < 2 && !/^\d+$/.test(raw)) return;
        if (stopwords.has(raw)) return;
        if (dropBrandNoise && brandNoise.has(raw)) return;
        out.push(stemToken(raw));
      });
      return out;
    }

    function canonicalConcepts(text) {
      const concepts = new Set();
      tokensFromText(text).forEach((raw) => {
        const stemmed = stemToken(raw);
        if (tokenToConcept.has(raw)) concepts.add(tokenToConcept.get(raw));
        else if (tokenToConcept.has(stemmed)) concepts.add(tokenToConcept.get(stemmed));
      });
      const lowered = String(text || "").toLowerCase();
      if (lowered.includes("break-glass") || lowered.includes("break glass")) concepts.add("kms");
      if (lowered.includes("rate limit") || lowered.includes("rate-limit")) concepts.add("ratelimit");
      if (lowered.includes("small file") || lowered.includes("small-file")) concepts.add("compaction");
      if (lowered.includes("dead letter") || lowered.includes("dead-letter")) concepts.add("streaming");
      if (lowered.includes("split brain") || lowered.includes("split-brain")) concepts.add("failover");
      if (lowered.includes("cross encoder") || lowered.includes("cross-encoder")) concepts.add("reranking");
      if (lowered.includes("error budget") || lowered.includes("data quality")) concepts.add("quality");
      if (lowered.includes("backward compatible") || lowered.includes("schema drift")) concepts.add("schema");
      return concepts;
    }

    function isFollowupQuery(query) {
      const stripped = String(query || "").trim();
      if (FOLLOWUP_PHRASE_RE.test(stripped)) return true;
      if (FOLLOWUP_PRONOUN_RE.test(stripped)) return true;
      const salient = extractSalientTokens(stripped, true);
      if (containsCjk(stripped)) {
        if (zhFollowupPrefixes.some((p) => stripped.startsWith(p))) return true;
        if (zhFollowupPronouns.some((p) => stripped.includes(p))) return true;
        if (salient.length > 0 && salient.length <= 2 && stripped.length <= 18) return true;
      }
      return salient.length > 0 && salient.length <= 3 && stripped.split(/\s+/).length <= 7;
    }

    function expandQueryTerms(query, maxTerms = 12) {
      const seen = [];
      for (const raw of tokensFromText(query)) {
        if (stopwords.has(raw) || (raw.length < 2 && !/^\d+$/.test(raw))) continue;
        if (!seen.includes(raw)) seen.push(raw);
        const concept = tokenToConcept.get(raw) || tokenToConcept.get(stemToken(raw));
        if (concept && conceptGroups[concept]) {
          for (const syn of conceptGroups[concept].slice(0, 3)) {
            if (!seen.includes(syn)) seen.push(syn);
          }
        }
        if (seen.length >= maxTerms) break;
      }
      return seen.slice(0, maxTerms);
    }

    function querySparseVector(query) {
      const counts = {};
      tokensFromText(query).forEach((raw) => {
        if (raw.length < 2 && !/^\d+$/.test(raw)) return;
        if (stopwords.has(raw)) return;
        const stemmed = stemToken(raw);
        counts[stemmed] = (counts[stemmed] || 0) + 1;
      });
      return buildSparseVector(counts, Array.from(canonicalConcepts(query)));
    }

    return {
      stopwords,
      brandNoise,
      extractZhBridgeTokens,
      extractSalientTokens,
      canonicalConcepts,
      isFollowupQuery,
      expandQueryTerms,
      querySparseVector,
    };
  }

  async function ensureSnapshot() {
    if (!snapshotPromise) {
      snapshotPromise = fetch(SNAPSHOT_URL, { cache: "no-store" })
        .then(async (res) => {
          if (!res.ok) throw new Error(`Failed to load demo snapshot (${res.status})`);
          return res.json();
        })
        .then((snapshot) => {
          const lex = makeLexiconHelpers(snapshot.lexicon || {});
          const preparedChunks = (snapshot.chunks || []).map((chunk) => ({
            doc_id: chunk.doc_id,
            title: chunk.title,
            chunk_index: chunk.chunk_index,
            citation_id: chunk.citation_id || `${chunk.doc_id}#${chunk.chunk_index}`,
            section_path: chunk.section_path,
            content: chunk.content,
            category: String(chunk.category || "").toLowerCase(),
            acl_tags: (chunk.acl_tags || []).map((t) => String(t).toLowerCase()),
            term_counts: chunk.term_counts || {},
            section_terms: new Set(chunk.section_terms || []),
            vector: buildSparseVector(chunk.embed_terms || {}, chunk.concepts || []),
          }));
          state = {
            snapshot,
            lex,
            chunks: preparedChunks,
            chunkZhSummaries: snapshot.chunk_zh_summaries || {},
            traces: (snapshot.seed_traces || []).slice(),
          };
          return state;
        });
    }
    return snapshotPromise;
  }

  function intersectSets(setA, setB) {
    let count = 0;
    setA.forEach((item) => {
      if (setB.has(item)) count += 1;
    });
    return count;
  }

  function hasSetOverlap(setA, setB) {
    for (const item of setA) {
      if (setB.has(item)) return true;
    }
    return false;
  }

  function reciprocalRankFusion(vectorHits, ftsHits, topK, rrfK) {
    const merged = new Map();

    vectorHits.forEach((hit, idx) => {
      const rank = idx + 1;
      const key = hit.citation_id;
      const entry = merged.get(key) || { ...hit, rrf_score: 0 };
      entry.vector_score = hit.vector_score;
      entry.vector_rank = rank;
      entry.rrf_score += 1.0 / (rrfK + rank);
      merged.set(key, entry);
    });

    ftsHits.forEach((hit, idx) => {
      const rank = idx + 1;
      const key = hit.citation_id;
      const entry = merged.get(key) || { ...hit, rrf_score: 0 };
      entry.fts_score = hit.fts_score;
      entry.fts_rank = rank;
      entry.rrf_score += 1.0 / (rrfK + rank);
      merged.set(key, entry);
    });

    return Array.from(merged.values())
      .sort((a, b) => {
        if (b.rrf_score !== a.rrf_score) return b.rrf_score - a.rrf_score;
        if (b.vector_score !== a.vector_score) return b.vector_score - a.vector_score;
        return b.fts_score - a.fts_score;
      })
      .slice(0, topK);
  }

  function retrieve(query, { topK, mode, category, aclTags }) {
    const effectiveAcl = Array.from(
      new Set((aclTags || []).map((t) => String(t).trim().toLowerCase()).filter(Boolean))
    ).sort();
    // Fail closed when caller supplies zero ACL tags.
    if (!effectiveAcl.length) return [];

    const aclSet = new Set(effectiveAcl);
    const normalizedCat = category ? String(category).trim().toLowerCase() : null;
    const pool = state.chunks.filter((chunk) => {
      if (normalizedCat && chunk.category !== normalizedCat) return false;
      return chunk.acl_tags.some((tag) => aclSet.has(tag));
    });
    if (!pool.length) return [];

    const queryVec = state.lex.querySparseVector(query);
    const queryTerms = state.lex.extractSalientTokens(query, false);
    const queryTermSet = new Set(queryTerms);
    const rrfK = Number((state.snapshot.meta && state.snapshot.meta.rrf_k) || 60);
    const candidateK = Math.max(topK * 4, 20);

    const vectorScored = pool
      .map((chunk) => ({ chunk, score: cosineSparse(queryVec, chunk.vector) }))
      .sort((a, b) => b.score - a.score);

    const ftsScored = [];
    if (queryTermSet.size > 0) {
      const totalDocs = pool.length;
      const docFreq = {};
      queryTermSet.forEach((term) => {
        docFreq[term] = pool.reduce(
          (acc, chunk) =>
            acc + (chunk.term_counts[term] > 0 || chunk.section_terms.has(term) ? 1 : 0),
          0
        );
      });

      pool.forEach((chunk) => {
        let score = 0;
        queryTermSet.forEach((term) => {
          const tf = chunk.term_counts[term] || 0;
          const secBoost = chunk.section_terms.has(term) ? 1.5 : 0;
          if (tf > 0 || secBoost > 0) {
            const idf = Math.log((totalDocs + 1.0) / (docFreq[term] + 0.5)) + 1.0;
            const normTf = tf / (tf + 1.5) + secBoost * 0.4;
            score += normTf * idf;
          }
        });
        if (score > 0) {
          ftsScored.push({ chunk, score: (score / Math.max(1, queryTermSet.size)) * 0.35 });
        }
      });
      ftsScored.sort((a, b) => b.score - a.score);
    }

    const toHit = (chunk, vecScore, ftsScore) => ({
      citation_id: chunk.citation_id,
      doc_id: chunk.doc_id,
      title: chunk.title,
      chunk_index: chunk.chunk_index,
      section_path: chunk.section_path,
      content: chunk.content,
      category: chunk.category,
      acl_tags: chunk.acl_tags.slice(),
      vector_score: vecScore,
      fts_score: ftsScore,
      rrf_score: 0,
      rerank_score: 0,
      vector_rank: null,
      fts_rank: null,
    });

    const vectorHits = vectorScored.slice(0, candidateK).map((x) => toHit(x.chunk, x.score, 0));
    const ftsHits = ftsScored.slice(0, candidateK).map((x) => toHit(x.chunk, 0, x.score));

    if (mode === "vector_only") {
      return vectorHits.slice(0, topK).map((hit, idx) => ({
        ...hit,
        vector_rank: idx + 1,
        rrf_score: hit.vector_score,
      }));
    }
    if (mode === "fts_only") {
      return ftsHits.slice(0, topK).map((hit, idx) => ({
        ...hit,
        fts_rank: idx + 1,
        rrf_score: hit.fts_score,
      }));
    }
    return reciprocalRankFusion(vectorHits, ftsHits, topK, rrfK);
  }

  function heuristicRerank(query, chunks, topK) {
    if (!chunks.length) return [];
    const { extractSalientTokens, canonicalConcepts } = state.lex;

    const queryTokens = extractSalientTokens(query, true);
    const queryTermSet = new Set(queryTokens);
    const queryConcepts = canonicalConcepts(query);
    const queryIds = extractIdentifiers(query);
    const queryKeys = extractConfigKeys(query);
    const queryBigrams = extractBigrams(queryTokens);

    const maxRrf = chunks.reduce((m, c) => Math.max(m, c.rrf_score || 0), 0);
    const wantsValue =
      /\b(?:what|how much|how many|threshold|limit|ttl|rto|rpo|cost|rate|budget)\b/i.test(query);

    const scored = chunks.map((chunk) => {
      const fullText = `${chunk.title} ${chunk.section_path}\n${chunk.content}`;
      const fullUpper = fullText.toUpperCase();
      const fullLower = fullText.toLowerCase();

      const chunkTokens = extractSalientTokens(fullText, false);
      const chunkTermSet = new Set(chunkTokens);
      const chunkConcepts = canonicalConcepts(fullText);
      const chunkBigrams = extractBigrams(chunkTokens);

      const sectionText = `${chunk.title} ${chunk.section_path}`;
      const sectionTerms = new Set(extractSalientTokens(sectionText, true));
      const sectionConcepts = canonicalConcepts(sectionText);

      const termDenom = Math.max(1, queryTermSet.size);
      const termCov = intersectSets(queryTermSet, chunkTermSet) / termDenom;
      const conceptCov = queryConcepts.size
        ? intersectSets(queryConcepts, chunkConcepts) / queryConcepts.size
        : termCov;
      const sectionTermCov = intersectSets(queryTermSet, sectionTerms) / termDenom;
      const sectionConceptCov = queryConcepts.size
        ? intersectSets(queryConcepts, sectionConcepts) / queryConcepts.size
        : 0;
      const sectionCov = Math.max(sectionTermCov, sectionConceptCov * 0.85);

      const exactHits = queryIds.filter((qid) => fullUpper.includes(qid)).length;
      const keyHits = queryKeys.filter((key) => fullLower.includes(key)).length;
      const exactBonus = Math.min(0.35, exactHits * 0.22 + keyHits * 0.14);

      let bigramBonus = 0;
      if (queryBigrams.size > 0) {
        const bigramHits = intersectSets(queryBigrams, chunkBigrams);
        bigramBonus = Math.min(0.18, (bigramHits / queryBigrams.size) * 0.24);
      }

      const rrfPrior = maxRrf > 0 ? chunk.rrf_score / maxRrf : 0;
      const factBonus = wantsValue && NUMERIC_FACT_RE.test(chunk.content) ? 0.04 : 0;

      const raw =
        0.26 * termCov +
        0.16 * conceptCov +
        0.14 * sectionCov +
        0.18 * rrfPrior +
        exactBonus +
        bigramBonus +
        factBonus;
      const clamped = Number(Math.max(0, Math.min(1, raw)).toFixed(6));
      return { ...chunk, rerank_score: clamped };
    });

    scored.sort((a, b) => {
      if (b.rerank_score !== a.rerank_score) return b.rerank_score - a.rerank_score;
      if (b.rrf_score !== a.rrf_score) return b.rrf_score - a.rrf_score;
      if (b.vector_score !== a.vector_score) return b.vector_score - a.vector_score;
      return b.fts_score - a.fts_score;
    });

    const selected = [];
    const remaining = scored.slice();
    const docCounts = new Map();
    while (remaining.length && selected.length < topK) {
      let bestIdx = 0;
      let bestKey = null;
      for (let i = 0; i < remaining.length; i += 1) {
        const item = remaining[i];
        const adjusted = item.rerank_score - 0.14 * Math.max(0, (docCounts.get(item.doc_id) || 0) - 1);
        const key = [adjusted, item.rrf_score, item.vector_score];
        if (
          !bestKey ||
          key[0] > bestKey[0] ||
          (key[0] === bestKey[0] && key[1] > bestKey[1]) ||
          (key[0] === bestKey[0] && key[1] === bestKey[1] && key[2] > bestKey[2])
        ) {
          bestIdx = i;
          bestKey = key;
        }
      }
      const [chosen] = remaining.splice(bestIdx, 1);
      selected.push(chosen);
      docCounts.set(chosen.doc_id, (docCounts.get(chosen.doc_id) || 0) + 1);
    }
    return selected;
  }

  function contextualizeQuery(query, history) {
    if (!history.length || !state.lex.isFollowupQuery(query)) return query;
    const userTurns = history
      .filter((msg) => String(msg.role || "").toLowerCase() === "user")
      .map((msg) => String(msg.content || "").trim())
      .filter(Boolean);
    if (!userTurns.length) return query;

    const lastUser = userTurns[userTurns.length - 1];
    const priorCandidates = [
      ...extractIdentifiers(lastUser),
      ...extractConfigKeys(lastUser),
      ...state.lex.extractSalientTokens(lastUser, true),
    ];
    const currentTerms = new Set(state.lex.extractSalientTokens(query, true));
    const anchors = [];
    for (const item of priorCandidates) {
      const norm = item.toLowerCase();
      if (!currentTerms.has(norm) && !anchors.includes(norm)) {
        anchors.push(norm);
      }
      if (anchors.length >= 4) break;
    }
    return anchors.length ? `${anchors.join(" ")} ${query}`.trim() : query;
  }

  function conceptCoverage(query, chunks) {
    const queryTerms = Array.from(new Set(state.lex.extractSalientTokens(query, true)));
    if (!queryTerms.length) return { coverage: 0, matchedCount: 0, totalTerms: 0, matched: [] };

    const combined = chunks.map((c) => `${c.section_path}\n${c.content}`).join("\n");
    const evidenceStems = new Set(state.lex.extractSalientTokens(combined, false));
    const evidenceConcepts = state.lex.canonicalConcepts(combined);

    const matched = queryTerms.filter((term) => {
      const termConcepts = state.lex.canonicalConcepts(term);
      return evidenceStems.has(term) || hasSetOverlap(termConcepts, evidenceConcepts);
    });
    return {
      coverage: matched.length / queryTerms.length,
      matchedCount: matched.length,
      totalTerms: queryTerms.length,
      matched,
    };
  }

  function gradeEvidence(query, chunks) {
    if (!chunks.length) {
      return {
        sufficient: false,
        reason: "No accessible chunks matched the query and ACL filter.",
      };
    }

    const total = conceptCoverage(query, chunks);
    let bestCov = 0;
    let bestCount = 0;
    let bestTerms = [];
    chunks.forEach((chunk) => {
      const res = conceptCoverage(query, [chunk]);
      if (res.coverage > bestCov) {
        bestCov = res.coverage;
        bestCount = res.matchedCount;
        bestTerms = res.matched;
      }
    });

    const maxVec = chunks.reduce((m, c) => Math.max(m, c.vector_score || 0), 0);
    const maxFts = chunks.reduce((m, c) => Math.max(m, c.fts_score || 0), 0);
    const maxRerank = chunks.reduce((m, c) => Math.max(m, c.rerank_score || 0), 0);
    const signalOk = maxVec > 0 ? maxVec >= 0.22 : maxFts >= 0.05;

    const queryIds = extractIdentifiers(query);
    const combinedUpper = chunks.map((c) => `${c.section_path}\n${c.content}`).join("\n").toUpperCase();
    const idMissing = queryIds.length > 0 && !queryIds.some((qid) => combinedUpper.includes(qid));

    let sufficient = false;
    let reason = "";
    if (idMissing) {
      reason = `Exact identifier ${queryIds[0]} was not found in retrieved evidence.`;
    } else if (!signalOk) {
      reason = `Low retrieval signal (max_vec=${maxVec.toFixed(3)}, max_fts=${maxFts.toFixed(3)}); refusing weak match.`;
    } else if (total.totalTerms <= 2) {
      sufficient = bestCov >= 0.5 && bestCount >= 1;
      reason = sufficient
        ? `Grounded ${bestCount}/${total.totalTerms} substantive terms in best chunk (${bestTerms.join(", ")}).`
        : `Insufficient term grounding (${bestCount}/${total.totalTerms}).`;
    } else {
      const rerankBoosted = maxRerank >= 0.48 && bestCov >= 0.35 && bestCount >= 3;
      sufficient = (bestCov >= 0.5 && bestCount >= 2) || rerankBoosted;
      reason = sufficient
        ? `Best chunk grounds ${bestCount}/${total.totalTerms} substantive terms (best_chunk_cov=${bestCov.toFixed(2)}, total_cov=${total.coverage.toFixed(2)}).`
        : `No single chunk grounds sufficient evidence (best=${bestCount}/${total.totalTerms}, cov=${bestCov.toFixed(2)}, all=${total.matchedCount}/${total.totalTerms}).`;
    }

    if (sufficient) {
      const queryTerms = new Set(state.lex.extractSalientTokens(query, true));
      const queryConcepts = state.lex.canonicalConcepts(query);
      const combined = chunks.map((c) => `${c.section_path} ${c.content}`).join("\n");
      const evTerms = new Set(state.lex.extractSalientTokens(combined, false));
      const evConcepts = state.lex.canonicalConcepts(combined);
      if (!hasSetOverlap(queryTerms, evTerms) && !hasSetOverlap(queryConcepts, evConcepts)) {
        sufficient = false;
        reason = "Safety floor triggered: zero substantive term overlap with retrieved chunks.";
      }
    }

    return { sufficient, reason };
  }

  const WANTS_CODE_RE = /\b(?:command|cli|sql|syntax)\b/i;
  const BULLET_LINE_RE = /^\s*(?:[-*]|\d+\.)\s+/;
  const TRAILING_INCLUDING_RE = /,?\s+including\s*[:：]\s*$/i;
  const CODE_LINE_RE =
    /^(?:SET\s+LOCAL\b|WITH\s*\(|CREATE\s+(?:INDEX|TABLE)\b|ALTER\s+TABLE\b|SELECT\s+|FROM\s+|WHERE\s+|ON\s+[a-zA-Z_]|USING\s+[a-zA-Z_]|HTTP\/\d\.\d\b|kafka-[a-z-]+|nimbus-[a-z-]+\s+\S|\{\s*")/i;
  const DEDUP_STRIP_RE = /[^a-z0-9\u4e00-\u9fff]+/g;

  function startsInCodeFence(lines) {
    const fences = lines
      .map((line) => line.trim())
      .filter((line) => line.startsWith("```") || line.startsWith("~~~"));
    return fences.length % 2 === 1 && (fences[0] === "```" || fences[0] === "~~~");
  }

  function normalizeSentenceEnding(text, isZh) {
    const cleaned = String(text || "")
      .trim()
      .replace(/[.;:,；：，\s]+$/, "");
    if (!cleaned) return "";
    if (isZh) {
      return /[。！？]$/.test(cleaned) ? cleaned : `${cleaned}。`;
    }
    return /[.!?]$/.test(cleaned) ? cleaned : `${cleaned}.`;
  }

  function dedupKey(text) {
    return String(text || "")
      .toLowerCase()
      .replace(DEDUP_STRIP_RE, "");
  }

  function cleanCandidateLine(rawPart, wantsCode = false) {
    const stripped = String(rawPart || "").trim();
    if (!stripped) return null;
    if (SECTION_LINE_RE.test(stripped)) return null;
    if (stripped.startsWith("```") || stripped.startsWith("~~~")) return null;
    if (stripped.startsWith("-- ")) return null;
    if (stripped.startsWith("# ") && !/\d|=/.test(stripped)) return null;
    if (stripped.startsWith("|")) {
      const inner = stripped.replace(/[|\s]/g, "");
      if (inner && /^[-:]+$/.test(inner)) return null;
    }
    if (!wantsCode) {
      if (CODE_LINE_RE.test(stripped)) return null;
      if (stripped.endsWith("\\")) return null;
    }

    let cleaned = stripped.replace(/^\s*(?:[-*]|\d+\.)\s+/, "").trim();
    cleaned = cleaned.replace(/^\s*#+\s+/, "").trim();
    if (cleaned.startsWith("|") && cleaned.endsWith("|")) {
      const cells = cleaned
        .slice(1, -1)
        .split("|")
        .map((c) => c.trim())
        .filter(Boolean);
      if (cells.length < 2) return null;
      if (!cleaned.includes("`") && !cleaned.includes("**") && !/\d/.test(cleaned)) return null;
      cleaned = cells.join(" — ");
    }
    cleaned = cleaned.replace(TRAILING_INCLUDING_RE, "").trim();
    if (cleaned.endsWith(":") || cleaned.endsWith("：")) return null;
    const backticks = (cleaned.match(/`/g) || []).length;
    if (backticks % 2 === 1) return null;
    if (cleaned.length < 18) return null;
    return cleaned;
  }

  function escapeRegExp(str) {
    return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function generateCitedAnswer(query, chunks) {
    if (!chunks.length) return "No supporting documents were retrieved for this request.";
    const { extractSalientTokens, canonicalConcepts } = state.lex;
    const queryTerms = new Set(extractSalientTokens(query, true).filter((t) => t.length >= 2));
    const queryConcepts = canonicalConcepts(query);
    const queryIds = extractIdentifiers(query);
    const queryKeys = extractConfigKeys(query);
    const queryAcronyms = Array.from(new Set(query.match(/\b[A-Z]{2,6}\b/g) || []));
    const shortParams = new Set();
    const shortParamRe = /\b([a-z])\s+(?:and|or|values|=)\b/g;
    let spMatch;
    const loweredQuery = query.toLowerCase();
    while ((spMatch = shortParamRe.exec(loweredQuery)) !== null) {
      shortParams.add(spMatch[1]);
    }
    const zhShortParamRe = /(?:^|[^a-z0-9])([a-z])\s*(?:與|和|及|跟|參數|數值|值)/g;
    while ((spMatch = zhShortParamRe.exec(loweredQuery)) !== null) {
      shortParams.add(spMatch[1]);
    }
    const isZh = containsCjk(query);
    const wantsCode = WANTS_CODE_RE.test(query) || ["指令", "語法"].some((cue) => query.includes(cue));

    const candidates = [];
    const seenKeys = new Set();

    function scoreCandidate(cleaned, blockRank, rankScale = 0.7, rankStep = 0.12) {
      const partTerms = new Set(extractSalientTokens(cleaned, true));
      const partConcepts = canonicalConcepts(cleaned);
      const termHits = intersectSets(queryTerms, partTerms);
      const conceptHits = intersectSets(queryConcepts, partConcepts);
      const upperCleaned = cleaned.toUpperCase();
      const lowerCleaned = cleaned.toLowerCase();

      const idBonus = queryIds.some((qid) => upperCleaned.includes(qid)) ? 2.8 : 0;
      const keyBonus = 1.6 * queryKeys.filter((k) => lowerCleaned.includes(k)).length;
      const acronymBonus =
        1.6 *
        queryAcronyms.filter((acr) => new RegExp(`\\b${escapeRegExp(acr)}\\b`).test(cleaned))
          .length;
      const paramBonus = Array.from(shortParams).some((p) =>
        new RegExp(`\\b${escapeRegExp(p)}\\s*=`).test(lowerCleaned)
      )
        ? 1.8
        : 0;

      if (
        termHits === 0 &&
        conceptHits === 0 &&
        idBonus === 0 &&
        keyBonus === 0 &&
        acronymBonus === 0 &&
        paramBonus === 0
      ) {
        return null;
      }

      const factBonus = FACT_SIGNAL_RE.test(cleaned) ? 0.85 : 0;
      const rankBonus = Math.max(0, rankScale - blockRank * rankStep);
      return (
        termHits * 1.3 +
        conceptHits * 0.85 +
        idBonus +
        keyBonus +
        acronymBonus +
        paramBonus +
        factBonus +
        rankBonus
      );
    }

    chunks.forEach((chunk, blockRank) => {
      const zhSummaryLines = isZh ? state.chunkZhSummaries[chunk.citation_id] : null;
      if (Array.isArray(zhSummaryLines) && zhSummaryLines.length) {
        zhSummaryLines.forEach((rawSummary) => {
          const cleaned = String(rawSummary || "").trim();
          if (!cleaned || cleaned.endsWith(":") || cleaned.endsWith("：")) return;
          const key = dedupKey(cleaned);
          if (!key || seenKeys.has(key)) return;
          seenKeys.add(key);
          const score = scoreCandidate(cleaned, blockRank, 1.15, 0.22);
          if (score !== null) {
            candidates.push({
              score,
              docId: chunk.doc_id,
              citationId: chunk.citation_id,
              text: cleaned,
            });
          }
        });
        return;
      }

      const bodyLines = chunk.content.split(/\r?\n/);
      let inCodeFence = startsInCodeFence(bodyLines);
      bodyLines.forEach((rawLine) => {
        const trimmed = rawLine.trim();
        if (trimmed.startsWith("```") || trimmed.startsWith("~~~")) {
          inCodeFence = !inCodeFence;
          return;
        }
        if (inCodeFence && !wantsCode) return;
        const parts =
          inCodeFence || (BULLET_LINE_RE.test(rawLine) && rawLine.length <= 340)
            ? [rawLine]
            : rawLine.split(SENTENCE_SPLIT_RE);
        parts.forEach((part) => {
          const cleaned = cleanCandidateLine(part, wantsCode);
          if (!cleaned) return;
          const key = dedupKey(cleaned);
          if (!key || seenKeys.has(key)) return;
          seenKeys.add(key);
          const score = scoreCandidate(cleaned, blockRank);
          if (score !== null) {
            candidates.push({
              score,
              docId: chunk.doc_id,
              citationId: chunk.citation_id,
              text: cleaned,
            });
          }
        });
      });
    });

    candidates.sort((a, b) => b.score - a.score);

    const maxBullets = isZh ? 4 : 5;
    const selected = [];
    const usedDocs = new Set();
    const topScore = candidates.length ? candidates[0].score : 0;

    for (const item of candidates) {
      if (usedDocs.has(item.docId)) continue;
      if (selected.length && item.score < topScore * 0.55) continue;
      selected.push(item);
      usedDocs.add(item.docId);
      if (selected.length >= 3) break;
    }

    if (selected.length < maxBullets) {
      const usedKeys = new Set(selected.map((s) => dedupKey(s.text)));
      for (const item of candidates) {
        const key = dedupKey(item.text);
        if (usedKeys.has(key)) continue;
        if (isZh && selected.length >= 3 && item.score < topScore * 0.35) continue;
        selected.push(item);
        usedKeys.add(key);
        if (selected.length >= maxBullets) break;
      }
    }

    const intro = isZh
      ? "根據您有權存取的 Nimbus 技術文件，重點整理如下："
      : "Based on the retrieved Nimbus documentation:";

    if (!selected.length) {
      const first = chunks[0];
      const zhFallback = isZh ? state.chunkZhSummaries[first.citation_id] : null;
      let fallback = "";
      if (Array.isArray(zhFallback) && zhFallback.length) {
        fallback = zhFallback[0];
      } else {
        const bodyLines = first.content.split(/\r?\n/);
        let inCodeFence = startsInCodeFence(bodyLines);
        for (const rawLine of bodyLines) {
          const trimmed = rawLine.trim();
          if (trimmed.startsWith("```") || trimmed.startsWith("~~~")) {
            inCodeFence = !inCodeFence;
            continue;
          }
          if (inCodeFence && !wantsCode) continue;
          const cleaned = cleanCandidateLine(rawLine, wantsCode);
          if (cleaned) {
            fallback = cleaned.slice(0, 260);
            break;
          }
        }
      }
      if (!fallback) fallback = first.content.trim().slice(0, 260);
      const ending = normalizeSentenceEnding(fallback, containsCjk(fallback));
      return `${intro}\n- ${ending} [${first.citation_id}]`;
    }

    const lines = [intro];
    selected.forEach((item) => {
      const ending = normalizeSentenceEnding(item.text, containsCjk(item.text));
      lines.push(`- ${ending} [${item.citationId}]`);
    });
    return lines.join("\n");
  }

  function verifyCitations(answer, chunks, abstained) {
    if (abstained) return { citations: [], validity: 1.0 };
    const map = new Map(chunks.map((c) => [c.citation_id, c]));
    const seen = [];
    CITATION_RE.lastIndex = 0;
    let match;
    while ((match = CITATION_RE.exec(answer)) !== null) {
      if (!seen.includes(match[1])) seen.push(match[1]);
    }
    if (!seen.length) return { citations: [], validity: 0.0 };

    let validCount = 0;
    const citations = seen.map((cid) => {
      const chunk = map.get(cid);
      const valid = Boolean(chunk);
      if (valid) validCount += 1;
      const [docId, idxStr] = cid.split("#");
      return {
        citation_id: cid,
        doc_id: docId,
        chunk_index: Number(idxStr),
        section_path: chunk ? chunk.section_path : null,
        valid,
      };
    });
    return { citations, validity: Number((validCount / seen.length).toFixed(4)) };
  }

  function chunkAnswerForStream(answer) {
    if (!answer) return [];
    const lines = answer.split(/(\n)/);
    const deltas = [];
    lines.forEach((part) => {
      if (!part) return;
      if (part === "\n" || part.length <= 90) {
        deltas.push(part);
      } else {
        const words = part.split(" ");
        let buf = [];
        let len = 0;
        words.forEach((word) => {
          const add = word.length + (buf.length ? 1 : 0);
          if (buf.length && len + add > 70) {
            deltas.push(`${buf.join(" ")} `);
            buf = [word];
            len = word.length;
          } else {
            buf.push(word);
            len += add;
          }
        });
        if (buf.length) deltas.push(buf.join(" "));
      }
    });
    return deltas;
  }

  function estimateTokens(text) {
    const trimmed = String(text || "").trim();
    return trimmed ? trimmed.split(/\s+/).length : 1;
  }

  function executeWorkflow(payload) {
    const tStart = performance.now();
    const query = String(payload.query || "").trim();
    const mode = payload.mode || "hybrid_rrf";
    const category = payload.category ? String(payload.category).trim().toLowerCase() : null;
    const effectiveAcl = Array.from(
      new Set((payload.acl_tags || []).map((t) => String(t).trim().toLowerCase()).filter(Boolean))
    ).sort();
    const topK = Math.max(1, Math.min(20, Number(payload.top_k || 5)));
    const enableRerank = Boolean(payload.enable_rerank);
    const conversationId = payload.conversation_id || null;
    const maxRetries = Number((state.snapshot.meta && state.snapshot.meta.max_retries) ?? 1);

    let history = [];
    if (Array.isArray(payload.chat_history)) {
      history = payload.chat_history;
    } else if (conversationId && conversationStore.has(conversationId)) {
      history = conversationStore.get(conversationId).slice(-10);
    }

    const nodePath = [];
    const stepLatencies = {};
    const nodeEvents = [];
    let promptTokens = 0;
    let completionTokens = 0;

    const recordStep = (name, elapsedMs, pTok = 0, cTok = 0, extra = {}) => {
      nodePath.push(name);
      let label = name;
      let suffix = 2;
      while (Object.prototype.hasOwnProperty.call(stepLatencies, label)) {
        label = `${name}_${suffix}`;
        suffix += 1;
      }
      const rounded = Number(Math.max(0.05, elapsedMs).toFixed(3));
      stepLatencies[label] = rounded;
      promptTokens += pTok;
      completionTokens += cTok;
      nodeEvents.push({
        node: name,
        latency_ms: rounded,
        node_path: nodePath.slice(),
        ...extra,
      });
    };

    const tAnalyze = performance.now();
    const standaloneQuery = contextualizeQuery(query, history);
    recordStep(
      "analyze_query",
      performance.now() - tAnalyze,
      estimateTokens(query) + history.reduce((acc, m) => acc + estimateTokens(m.content), 0),
      estimateTokens(standaloneQuery) + 18,
      { standalone_query: standaloneQuery, retry_count: 0, rewritten_query: null }
    );

    let activeQuery = standaloneQuery;
    let rewrittenQuery = null;
    let retryCount = 0;
    let chunks = [];
    let grade = { sufficient: false, reason: "No evidence evaluated." };

    while (true) {
      const fetchK = enableRerank ? Math.min(20, Math.max(topK * 3, 12)) : topK;
      const tRet = performance.now();
      chunks = retrieve(activeQuery, {
        topK: fetchK,
        mode,
        category,
        aclTags: effectiveAcl,
      });
      recordStep("hybrid_retrieve", performance.now() - tRet, 0, 0, {
        standalone_query: standaloneQuery,
        rewritten_query: rewrittenQuery,
        retry_count: retryCount,
        retrieved_count: chunks.length,
      });

      if (enableRerank) {
        const tRerank = performance.now();
        chunks = heuristicRerank(standaloneQuery, chunks, topK);
        recordStep("rerank_evidence", performance.now() - tRerank, 0, 0, {
          standalone_query: standaloneQuery,
          rewritten_query: rewrittenQuery,
          retry_count: retryCount,
          retrieved_count: chunks.length,
        });
      }

      const tGrade = performance.now();
      grade = gradeEvidence(standaloneQuery, chunks);
      const evidenceTokens = chunks.reduce((acc, c) => acc + estimateTokens(c.content), 0);
      recordStep(
        "grade_evidence",
        performance.now() - tGrade,
        estimateTokens(standaloneQuery) + evidenceTokens,
        estimateTokens(grade.reason) + 12,
        {
          standalone_query: standaloneQuery,
          rewritten_query: rewrittenQuery,
          retry_count: retryCount,
          retrieved_count: chunks.length,
        }
      );

      if (grade.sufficient || retryCount >= maxRetries) break;

      const tRewrite = performance.now();
      const expanded = state.lex.expandQueryTerms(standaloneQuery, 10);
      rewrittenQuery = expanded.length ? expanded.join(" ") : standaloneQuery;
      activeQuery = rewrittenQuery;
      retryCount += 1;
      recordStep(
        "rewrite_query",
        performance.now() - tRewrite,
        estimateTokens(standaloneQuery) + 16,
        estimateTokens(rewrittenQuery),
        {
          standalone_query: standaloneQuery,
          rewritten_query: rewrittenQuery,
          retry_count: retryCount,
          retrieved_count: chunks.length,
        }
      );
    }

    let answer = "";
    let abstained = false;
    let abstentionReason = null;
    let citations = [];
    let citationValidity = 1.0;

    if (grade.sufficient) {
      const tGen = performance.now();
      answer = generateCitedAnswer(standaloneQuery, chunks);
      const verified = verifyCitations(answer, chunks, false);
      citations = verified.citations;
      citationValidity = verified.validity;
      const evidenceTokens = chunks.reduce((acc, c) => acc + estimateTokens(c.content), 0);
      recordStep(
        "generate_cited_answer",
        performance.now() - tGen,
        estimateTokens(standaloneQuery) + evidenceTokens + 24,
        estimateTokens(answer),
        {
          standalone_query: standaloneQuery,
          rewritten_query: rewrittenQuery,
          retry_count: retryCount,
          retrieved_count: chunks.length,
        }
      );
    } else {
      const tAbs = performance.now();
      abstained = true;
      abstentionReason = grade.reason;
      answer =
        containsCjk(query) || containsCjk(standaloneQuery)
          ? `無法從您目前權限可存取的技術文件中找到足夠依據來回答此問題（為避免幻覺已明確拒答）。原因：${grade.reason}`
          : "I cannot answer this question from the documentation you are authorized to access. " +
            `Reason: ${grade.reason}`;
      recordStep("abstain", performance.now() - tAbs, 0, 0, {
        standalone_query: standaloneQuery,
        rewritten_query: rewrittenQuery,
        retry_count: retryCount,
        retrieved_count: chunks.length,
      });
    }

    const totalLatencyMs = Number(Math.max(0.2, performance.now() - tStart).toFixed(3));
    const traceId = uuid();
    const finalResult = {
      trace_id: traceId,
      conversation_id: conversationId,
      query,
      standalone_query: standaloneQuery,
      rewritten_query: rewrittenQuery,
      retrieval_mode: mode,
      rerank_enabled: enableRerank,
      category_filter: category,
      acl_tags: effectiveAcl,
      answer,
      abstained,
      abstention_reason: abstentionReason,
      citations,
      citation_validity: citationValidity,
      retrieved_chunks: chunks,
      node_path: nodePath,
      step_latencies_ms: stepLatencies,
      total_latency_ms: totalLatencyMs,
      retry_count: retryCount,
      prompt_tokens: promptTokens,
      completion_tokens: completionTokens,
      total_tokens: promptTokens + completionTokens,
      estimated_cost_usd: 0.0,
      llm_provider: "mock",
      embedding_provider: "mock",
    };

    const traceSummary = {
      trace_id: traceId,
      conversation_id: conversationId,
      query,
      standalone_query: standaloneQuery,
      rewritten_query: rewrittenQuery,
      retrieval_mode: mode,
      rerank_enabled: enableRerank,
      category_filter: category,
      acl_tags: effectiveAcl,
      abstained,
      citation_validity: citationValidity,
      node_path: nodePath,
      step_latencies_ms: stepLatencies,
      total_latency_ms: totalLatencyMs,
      retry_count: retryCount,
      total_tokens: promptTokens + completionTokens,
      estimated_cost_usd: 0.0,
      llm_provider: "mock",
      embedding_provider: "mock",
      created_at: new Date().toISOString(),
    };
    state.traces.unshift(traceSummary);
    if (state.traces.length > 100) state.traces.length = 100;

    if (conversationId) {
      const existing = conversationStore.get(conversationId) || [];
      existing.push({ role: "user", content: query });
      existing.push({ role: "assistant", content: answer });
      conversationStore.set(conversationId, existing.slice(-20));
    }

    return { finalResult, nodeEvents };
  }

  window.RAGFoundryDemo = {
    async getHealth() {
      const s = await ensureSnapshot();
      const meta = s.snapshot.meta || {};
      return {
        status: "ok",
        app_name: meta.app_name || "RAG Foundry",
        mode: "static_demo",
        database_connected: true,
        schema_ready: true,
        document_count: meta.document_count || (s.snapshot.documents || []).length,
        chunk_count: meta.chunk_count || s.chunks.length,
        llm_provider: meta.llm_provider || "mock",
        llm_model: meta.llm_model || "grounded-mock-v1",
        embedding_provider: meta.embedding_provider || "mock",
        embedding_model: meta.embedding_model || "deterministic-hash-384",
        api_token_enabled: false,
      };
    },

    async getDocuments() {
      const s = await ensureSnapshot();
      const docs = s.snapshot.documents || [];
      return { count: docs.length, documents: docs };
    },

    async getTraces(limit = 30) {
      const s = await ensureSnapshot();
      const sliced = s.traces.slice(0, limit);
      return { count: sliced.length, traces: sliced };
    },

    async getEvalLatest() {
      const s = await ensureSnapshot();
      return s.snapshot.eval_latest || { run_group_id: null, runs: [] };
    },

    async runQuery(payload) {
      await ensureSnapshot();
      const { finalResult } = executeWorkflow(payload);
      return finalResult;
    },

    async runQueryStream(payload, callbacks = {}) {
      await ensureSnapshot();
      const { finalResult, nodeEvents } = executeWorkflow(payload);
      for (const evt of nodeEvents) {
        if (typeof callbacks.onNodeComplete === "function") callbacks.onNodeComplete(evt);
        await sleep(35);
      }
      const deltas = chunkAnswerForStream(finalResult.answer);
      for (const delta of deltas) {
        if (typeof callbacks.onAnswerDelta === "function") callbacks.onAnswerDelta({ delta });
        await sleep(16);
      }
      if (typeof callbacks.onFinal === "function") callbacks.onFinal(finalResult);
      return finalResult;
    },
  };
})();
