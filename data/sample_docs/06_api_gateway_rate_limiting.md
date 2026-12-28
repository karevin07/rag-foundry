---
doc_id: nim-api-ratelimit
title: API Gateway Rate Limiting and Error Codes
category: api
acl_tags: [public, engineering]
owner: api-platform
last_reviewed: 2026-10-18
status: accepted
---

# API Gateway Rate Limiting and Error Codes

## Token Bucket Algorithm

The Nimbus API Gateway protects downstream ingestion pipelines and query services using distributed Redis-backed token buckets keyed by `(tenant_id, route_group)`. Rate-limit windows refill continuously rather than resetting on minute boundaries to eliminate top-of-minute traffic spikes.

## Quota Tiers

| Tier | Sustained Rate | Burst Capacity | Max Concurrent Streams |
|---|---|---|---|
| `standard` | 120 req/min | 40 req | 10 |
| `pro` | 600 req/min | 150 req | 30 |
| `enterprise` | 2,400 req/min | 500 req | 100 |

Write endpoints (`/v1/ingest`, `/v1/backfill`) share a separate safety cap of **200 MB/min per tenant** regardless of request count to protect Kafka brokers from oversized payloads.

## Error Codes and Retry Contract

- **`NIM-ERR-4291` (Tenant Rate Limit Exceeded)**: returned with HTTP `429 Too Many Requests` when a tenant exhausts its sustained or burst bucket. Clients must honor the `Retry-After` header (in seconds) and apply full-jitter exponential backoff starting at **500 ms**, capped at **30 seconds**.
- **`NIM-ERR-4292` (Global Ingress Saturation)**: returned with HTTP `429` when cluster-wide ingress exceeds **25,000 events/sec**. Callers should degrade non-critical telemetry uploads first.
- **`NIM-ERR-4018` (Invalid or Expired API Token)**: returned with HTTP `401 Unauthorized` for missing or mismatched `Authorization: Bearer` or `X-API-Token` credentials.
- **`NIM-ERR-5302` (Transient Storage Timeout)**: returned with HTTP `503 Service Unavailable` when downstream object storage times out after 10 seconds.

```http
HTTP/1.1 429 Too Many Requests
Retry-After: 4
X-RateLimit-Limit: 600
X-RateLimit-Remaining: 0
Content-Type: application/json

{"error_code": "NIM-ERR-4291", "message": "Tenant rate limit exceeded", "retry_after_seconds": 4}
```

## Client Best Practices

- Batch small telemetry events up to **500 records** or **512 KB** per request before posting.
- Never retry `429` responses in tight loops without jitter; repeated retries extend bucket exhaustion and prolong incident recovery.
- Optional write authentication uses `API_TOKEN` verified with constant-time comparison (`hmac.compare_digest`).
