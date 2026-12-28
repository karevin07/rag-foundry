---
doc_id: nim-runbook-dr-failover
title: Multi-Region Disaster Recovery and Failover Runbook
category: runbook
acl_tags: [public, engineering, sre]
owner: platform-sre
last_reviewed: 2026-11-26
status: accepted
---

# Multi-Region Disaster Recovery and Failover Runbook

## Recovery Objectives and Topology

Nimbus operates an active-passive multi-region topology with primary production workloads in **`us-west-2`** and a warm standby environment in **`eu-central-1`**.

- **Recovery Time Objective (RTO)**: **15 minutes** from declared regional outage to restored read/write API availability.
- **Recovery Point Objective (RPO)**: **5 minutes** maximum acceptable data loss window for committed analytical events.
- **Replication Cadence**: Iceberg catalog metadata replicates asynchronously every **60 seconds**; PostgreSQL streaming replication maintains sub-second WAL lag under steady load.

## Split-Brain Fencing Safeguard

Before promoting the warm standby region, operators must activate the distributed fencing token **`NIM-DR-FENCE-01`** in global DNS and object-storage write policies. This revokes write leases from the degraded `us-west-2` ingestion fleet so duplicate Kafka offsets and diverging Iceberg manifest commits cannot occur during partial network partitions.

```bash
# Step 1: Verify standby catalog lag is inside the 5-minute RPO bound
nimbus-dr status --region eu-central-1

# Step 2: Fence primary writes and promote eu-central-1 warm standby
nimbus-dr fence --token NIM-DR-FENCE-01 --source us-west-2
nimbus-dr promote --target eu-central-1 --confirm-rpo-minutes 5
```

## Regional Cutover Checklist

1. Confirm primary region health checks have failed across **3 consecutive availability zones** for at least **2 minutes**.
2. Execute `nimbus-dr fence --token NIM-DR-FENCE-01` and verify write locks reject traffic from `us-west-2`.
3. Promote the `eu-central-1` PostgreSQL read replica and Iceberg catalog standby.
4. Shift API Gateway global routing weights to `100% eu-central-1` and monitor p95 query latency and Kafka lag for **30 minutes**.
5. Record actual cutover duration against the **15 minutes** RTO target in the post-incident report (`nim-pm-2026-09` template).

## Failback Policy

Failback to `us-west-2` is never automated during the same incident bridge. Engineering waits until primary infrastructure passes **24 hours** of synthetic soak testing and schedules failback during an approved weekend maintenance window.
