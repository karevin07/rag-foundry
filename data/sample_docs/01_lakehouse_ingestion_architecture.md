---
doc_id: nim-arch-lakehouse
title: Nimbus Lakehouse Ingestion Architecture
category: architecture
acl_tags: [public, engineering]
owner: data-platform-core
last_reviewed: 2026-10-15
status: accepted
---

# Nimbus Lakehouse Ingestion Architecture

## Overview

The Nimbus Data Platform processes analytical and operational events through a three-tier medallion lakehouse built on object storage and Apache Iceberg table formats. Every ingested batch passes through **Bronze** (immutable raw events), **Silver** (deduplicated, schema-validated, PII-masked records), and **Gold** (domain-curated aggregates for BI and ML features).

## Tier Specifications

### Bronze Layer

- Stores append-only Parquet payloads partitioned by `event_date` and `source_tenant`.
- Target file size is **128 MB to 256 MB**; raw micro-batches are staged before promotion to avoid metadata bloat.
- Retention window is **90 days** in standard object storage before automatic transition to cold archive storage.
- Schema drift is accepted without failing ingestion by recording unrecognized fields in an `_extra_json` column.

### Silver Layer

- Enforces strict Avro/JSON Schema contracts registered in the Nimbus Schema Registry.
- Deduplicates records over a **24-hour sliding watermark** keyed on `(tenant_id, event_id)`.
- Applies mandatory field-level masking and tokenization rules defined in `nim-gov-rbac-pii` before any downstream consumer can read Silver tables.
- Retention window is **365 days** for regulated financial and audit streams, and **180 days** for telemetry streams.

### Gold Layer

- Exposes business-aligned star schemas and daily materialized rollups refreshed after Silver SLA checks pass.
- Query engines read snapshots pinned to Iceberg snapshot tags to keep dashboards reproducible across intraday backfills.

## Table Maintenance and Compaction

Continuous streaming inserts create small Parquet files that degrade planner latency and inflate object-storage listing calls. Nimbus schedules asynchronous **rewrite_data_files** compaction jobs under the following thresholds:

```yaml
# Iceberg compaction policy for Nimbus Silver tables
compaction:
  schedule_cron: "*/30 * * * *"
  trigger_small_file_count: 500
  target_file_size_mb: 256
  max_concurrent_tasks: 8
  snapshot_expire_hours: 72
  orphan_file_cleanup_days: 7
```

Compaction concurrency is capped at **8 concurrent tasks** per warehouse cluster to prevent write-amplification storms documented in `nim-pm-2026-09`. Tables exceeding **2,000 uncompacted small files** automatically pause non-critical backfill DAGs and trigger the `lakehouse_small_files_high` alert.

## Recovery and Backfill Strategy

- Idempotent replays use deterministic partition overwrites scoped to `(event_date, source_tenant)`.
- Backfills older than **30 days** must run in the isolated `batch-backfill` compute pool so production Silver SLAs remain unaffected.
