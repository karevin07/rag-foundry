---
doc_id: nim-runbook-streaming-sla
title: Airflow and Kafka Streaming SLA Runbook
category: runbook
acl_tags: [public, engineering, sre]
owner: streaming-sre
last_reviewed: 2026-10-20
status: accepted
---

# Airflow and Kafka Streaming SLA Runbook

## Service Level Objectives

Nimbus guarantees bounded freshness between event emission and analytical visibility:

- **Bronze Kafka ingestion lag**: p95 end-to-end delivery under **45 seconds**, paging threshold at **120 seconds** for 5 consecutive minutes.
- **Silver Airflow DAG freshness**: hourly orchestration DAGs must complete within **15 minutes** after the top of the hour (`sla_miss_timeout = 15m`).
- **Gold dashboard publication**: daily business rollup completes by **06:00 UTC** with zero unresolved schema violations.

## Kafka Consumer Groups and Dead-Letter Queues

All production Kafka topics use **12 partitions** by default and `replication.factor = 3` with `min.insync.replicas = 2`. Poison messages that fail deserialization or schema validation after **3 exponential backoff retries** (2s, 8s, 30s) are routed to `<topic>.dlq` rather than blocking partition offsets.

```bash
# Inspect consumer lag for the primary Silver ingestion group
kafka-consumer-groups.sh \
  --bootstrap-server kafka-prod.nimbus.internal:9092 \
  --describe \
  --group nimbus-silver-ingestor

# Replay validated records from dead-letter queue after schema fix
nimbus-ctl dlq replay --topic events.orders.dlq --max-rate 500 --dry-run
```

## Incident Triage Checklist

### When Kafka Lag Exceeds 120 Seconds

1. Verify broker CPU and network saturation on the affected partition leaders.
2. Check whether an upstream producer burst tripped API Gateway throttling (`nim-api-ratelimit`) or flooded the topic above **25,000 events/sec**.
3. Scale the `nimbus-silver-ingestor` deployment up to **12 replicas** (1 replica per partition; scaling beyond 12 adds idle consumers).
4. Inspect `<topic>.dlq` write rate; if DLQ volume exceeds **1% of total ingress**, page the schema owner immediately.

### When Airflow DAG Misses the 15-Minute SLA

1. Open the Airflow task duration chart and separate queue wait time from task execution time.
2. Confirm the Iceberg compaction job has not exhausted `max_concurrent_tasks` or triggered object-storage lock contention (`nim-pm-2026-09`).
3. If a single partition task fails with `NIM-ERR-5302` (transient storage timeout), clear only that mapped task instance rather than restarting the full DAG.
4. For persistent backfill congestion, pause low-priority `analytics_backfill_*` DAGs until hourly SLAs recover for two consecutive cycles.

## Escalation Targets

- **Sev-1 (lag > 10 minutes or missed Gold 06:00 UTC SLA)**: page primary on-call via `pager:streaming-sre` and open an incident bridge.
- **Sev-2 (lag 2–10 minutes or DLQ spike > 1%)**: notify `#nimbus-streaming-ops` and assign triage owner within **15 minutes**.
