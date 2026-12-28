"""Deterministic text normalization, concept canonicalization, and FTS query helpers."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    {
        "a",
        "about",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "between",
        "both",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "during",
        "each",
        "for",
        "from",
        "get",
        "give",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "list",
        "may",
        "me",
        "more",
        "most",
        "much",
        "must",
        "no",
        "not",
        "of",
        "on",
        "only",
        "or",
        "our",
        "out",
        "over",
        "per",
        "should",
        "show",
        "so",
        "some",
        "such",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "this",
        "those",
        "to",
        "under",
        "up",
        "use",
        "used",
        "using",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "within",
        "without",
        "would",
    }
)

# Generic corpus/platform words that should not satisfy evidence grading on their own.
BRAND_NOISE_WORDS = frozenset(
    {
        "nimbus",
        "data",
        "platform",
        "document",
        "documents",
        "documentation",
        "guide",
        "system",
        "policy",
        "rule",
        "rules",
        "configured",
        "supported",
        "explain",
        "describe",
        "compare",
        "define",
        "value",
        "default",
        "maximum",
        "minimum",
        "nim",
    }
)

# Bidirectional domain concept groups for offline semantic matching and query expansion.
CONCEPT_GROUPS: dict[str, tuple[str, ...]] = {
    "latency": ("latency", "p95", "p99", "p50", "slow", "delay", "duration", "response", "lag"),
    "cost": (
        "cost",
        "finops",
        "budget",
        "spend",
        "spending",
        "billing",
        "expense",
        "expenses",
        "pricing",
        "guardrail",
        "guardrails",
        "cap",
    ),
    "privacy": (
        "privacy",
        "pii",
        "mask",
        "masking",
        "redact",
        "redaction",
        "personal",
        "tokenize",
        "tokenization",
        "sensitive",
        "anonymize",
        "anonymization",
    ),
    "access": (
        "acl",
        "rbac",
        "permission",
        "permissions",
        "access",
        "authorize",
        "authorization",
        "role",
        "roles",
    ),
    "ratelimit": (
        "throttle",
        "throttling",
        "ratelimit",
        "limit",
        "quota",
        "burst",
        "429",
        "rpm",
    ),
    "incident": ("outage", "incident", "postmortem", "failure", "root", "cause", "sev1", "sev2"),
    "vector": ("vector", "pgvector", "hnsw", "ivfflat", "embedding", "cosine", "recall", "ef"),
    "retention": ("retention", "retain", "purge", "expire", "expiration", "ttl", "lifecycle"),
    "kms": ("kms", "vault", "breakglass", "custody", "rotation", "key", "encryption", "hsm"),
    "compaction": ("compaction", "compact", "iceberg", "smallfile", "small", "manifest", "parquet"),
    "streaming": ("kafka", "airflow", "consumer", "dlq", "deadletter", "watermark", "dag", "sla"),
    "lakehouse": ("lakehouse", "bronze", "silver", "gold", "medallion", "ingest", "ingestion"),
    "vendor": ("vendor", "contract", "discount", "negotiated", "commitment", "tier", "unit"),
    "schema": (
        "schema",
        "avro",
        "compatibility",
        "compatible",
        "backward",
        "evolution",
        "deprecation",
        "column",
        "columns",
        "field",
        "fields",
        "deletion",
        "narrowing",
        "breaking",
        "contract",
    ),
    "quality": (
        "quality",
        "freshness",
        "drift",
        "anomaly",
        "anomalies",
        "null",
        "missing",
        "integrity",
        "referential",
        "quarantine",
        "slo",
        "volume",
        "completeness",
    ),
    "failover": (
        "failover",
        "disaster",
        "recovery",
        "dr",
        "rto",
        "rpo",
        "standby",
        "region",
        "cutover",
        "resilience",
        "promote",
        "fence",
        "splitbrain",
        "replica",
        "restore",
    ),
    "reranking": (
        "rerank",
        "reranker",
        "reranking",
        "matryoshka",
        "dimension",
        "dimensions",
        "footprint",
        "shrink",
        "compress",
        "cache",
        "serving",
        "crossencoder",
    ),
}

_TOKEN_TO_CONCEPT: dict[str, str] = {}
for _concept, _words in CONCEPT_GROUPS.items():
    for _word in _words:
        _TOKEN_TO_CONCEPT[_word] = _concept

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
_IDENTIFIER_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)+\b")
_CONFIG_KEY_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_FOLLOWUP_PRONOUN_RE = re.compile(
    r"\b(?:it|its|that|this|they|their|them|those|same|there)\b", re.IGNORECASE
)
_FOLLOWUP_PHRASE_RE = re.compile(
    r"^\s*(?:what about|how about|and what|and how|does that|does it|is it|also|why is that)\b",
    re.IGNORECASE,
)


def stem_token(token: str) -> str:
    """Apply lightweight deterministic English suffix normalization."""
    tok = token.lower()
    if len(tok) <= 3 or tok.isdigit():
        return tok
    if tok.endswith("ization") and len(tok) > 8:
        return tok[:-7] + "ize"
    if tok.endswith("ation") and len(tok) > 6:
        return tok[:-5] + "e"
    if tok.endswith("ment") and len(tok) > 6:
        return tok[:-4]
    if tok.endswith("ing") and len(tok) > 5:
        base = tok[:-3]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ed") and len(tok) > 4:
        base = tok[:-2]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if tok.endswith("es") and len(tok) > 4:
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith("ss") and len(tok) > 3:
        return tok[:-1]
    return tok


def extract_raw_tokens(text: str) -> list[str]:
    """Return lowercase alphanumeric tokens from text."""
    return [match.group(0).lower() for match in _TOKEN_RE.finditer(text)]


def extract_identifiers(text: str) -> list[str]:
    """Extract uppercase hyphenated technical codes (e.g. NIM-ERR-4291, INC-2026-0914)."""
    return [match.group(0).upper() for match in _IDENTIFIER_RE.finditer(text)]


def extract_config_keys(text: str) -> list[str]:
    """Extract snake_case configuration keys (e.g. max_concurrent_tasks, ef_search)."""
    return list(dict.fromkeys(match.group(0).lower() for match in _CONFIG_KEY_RE.finditer(text)))


def extract_bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    """Return adjacent token bigrams for phrase matching."""
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def is_followup_query(query: str) -> bool:
    """Detect whether a user question likely depends on prior conversation turns."""
    stripped = query.strip()
    if _FOLLOWUP_PHRASE_RE.search(stripped):
        return True
    if _FOLLOWUP_PRONOUN_RE.search(stripped):
        return True
    salient = extract_salient_tokens(stripped, drop_brand_noise=True)
    return 0 < len(salient) <= 3 and len(stripped.split()) <= 7


def extract_salient_tokens(text: str, *, drop_brand_noise: bool = False) -> list[str]:
    """Return normalized salient tokens, stripping stopwords and optional generic terms."""
    tokens: list[str] = []
    for raw in extract_raw_tokens(text):
        if len(raw) < 2 and not raw.isdigit():
            continue
        if raw in STOPWORDS:
            continue
        if drop_brand_noise and raw in BRAND_NOISE_WORDS:
            continue
        tokens.append(stem_token(raw))
    return tokens


def canonical_concepts(text: str) -> set[str]:
    """Map tokens in text to canonical domain concept labels."""
    concepts: set[str] = set()
    for raw in extract_raw_tokens(text):
        stemmed = stem_token(raw)
        if raw in _TOKEN_TO_CONCEPT:
            concepts.add(_TOKEN_TO_CONCEPT[raw])
        elif stemmed in _TOKEN_TO_CONCEPT:
            concepts.add(_TOKEN_TO_CONCEPT[stemmed])
    # Handle hyphenated phrases collapsed together
    lowered = text.lower()
    if "break-glass" in lowered or "break glass" in lowered:
        concepts.add("kms")
    if "rate limit" in lowered or "rate-limit" in lowered:
        concepts.add("ratelimit")
    if "small file" in lowered or "small-file" in lowered:
        concepts.add("compaction")
    if "dead letter" in lowered or "dead-letter" in lowered:
        concepts.add("streaming")
    if "split brain" in lowered or "split-brain" in lowered:
        concepts.add("failover")
    if "cross encoder" in lowered or "cross-encoder" in lowered:
        concepts.add("reranking")
    if "error budget" in lowered or "data quality" in lowered:
        concepts.add("quality")
    if "backward compatible" in lowered or "schema drift" in lowered:
        concepts.add("schema")
    return concepts


def expand_query_terms(query: str, max_terms: int = 12) -> list[str]:
    """Produce a deduplicated list of salient terms plus synonym expansions."""
    seen: list[str] = []
    for raw in extract_raw_tokens(query):
        if raw in STOPWORDS or (len(raw) < 2 and not raw.isdigit()):
            continue
        if raw not in seen:
            seen.append(raw)
        concept = _TOKEN_TO_CONCEPT.get(raw) or _TOKEN_TO_CONCEPT.get(stem_token(raw))
        if concept:
            for synonym in CONCEPT_GROUPS[concept][:3]:
                if synonym not in seen:
                    seen.append(synonym)
        if len(seen) >= max_terms:
            break
    return seen[:max_terms]


def build_pg_or_tsquery(query: str, max_terms: int = 16) -> str:
    """Build a safe PostgreSQL to_tsquery OR expression from arbitrary user input."""
    sanitized: list[str] = []
    for raw in extract_raw_tokens(query):
        if raw in STOPWORDS or (len(raw) < 2 and not raw.isdigit()):
            continue
        if raw not in sanitized:
            sanitized.append(raw)
        if len(sanitized) >= max_terms:
            break
    return " | ".join(sanitized)
