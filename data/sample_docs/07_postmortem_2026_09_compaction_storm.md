---
doc_id: nim-pm-2026-09
title: Postmortem INC-2026-0914 Silver Compaction Storm
category: postmortem
acl_tags: [public, engineering, sre]
owner: streaming-sre
last_reviewed: 2026-09-25
status: accepted
---

# Postmortem: INC-2026-0914 Silver Compaction Storm

## Incident Summary

- **Incident ID**: `INC-2026-0914`
- **Date**: 2026-09-14 (duration: **47 minutes**, 14:12 UTC – 14:59 UTC)
- **Severity**: Sev-1
- **Impact**: Silver Airflow hourly DAG missed its 15-minute SLA by 32 minutes and Gold telemetry rollups lagged by 41 minutes. Zero customer data was lost.

## Timeline (UTC)

- **14:00**: Scheduled backfill DAG for a 14-day telemetry replay launched concurrently with peak ingestion.
- **14:12**: Uncompacted small Parquet files crossed **4,200 files** on `silver.clickstream_events`, causing three overlapping compaction jobs to launch without a concurrency ceiling.
- **14:18**: Iceberg optimistic commit conflicts spiked to **68% retry rate**; Kafka ingestion lag climbed past **120 seconds** (`NIM-ERR-5302` timeouts rose on object-storage PUT calls).
- **14:31**: On-call SRE paused the backfill DAG and manually terminated duplicate compaction workers.
- **14:46**: Commit conflict rate returned below 2% and `nimbus-silver-ingestor` drained the backlog at 12 replicas.
- **14:59**: All hourly SLAs green; incident resolved.

## Root Cause

Two contributing flaws amplified each other:

1. The compaction scheduler lacked a per-cluster **concurrency cap** (`max_concurrent_tasks` was unlimited), allowing multiple overlapping `rewrite_data_files` jobs to contend on the same Iceberg manifest table.
2. The backfill DAG executed in the shared production compute pool instead of an isolated batch pool, dumping thousands of tiny files directly onto hot Silver partitions.

## Corrective Actions

- Implemented a hard limit of **`max_concurrent_tasks = 8`** and distributed advisory lock per Iceberg table (`nim-arch-lakehouse`).
- Isolated replays older than **30 days** and bulk backfills into the dedicated `batch-backfill` compute pool.
- Added automated alert `lakehouse_small_files_high` firing at **2,000 uncompacted small files** (updated in `nim-runbook-streaming-sla`).
- Added a FinOps guardrail alerting when retry-driven object-storage PUT costs exceed **150% of daily baseline**.
