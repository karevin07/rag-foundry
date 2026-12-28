---
doc_id: nim-spec-data-quality
title: Data Quality and Freshness SLO Specification
category: governance
acl_tags: [public, engineering, sre]
owner: data-reliability
last_reviewed: 2026-11-22
status: accepted
---

# Data Quality and Freshness SLO Specification

## Overview

Every production Silver and Gold table in the Nimbus Data Platform publishes automated data quality assertions evaluated immediately after batch promotion. Breaches route offending micro-batches into the quarantine schema before corrupt records can contaminate BI dashboards or ML feature stores.

## Core Data Quality SLO Targets

| SLO ID | Dimension | Target Threshold | Evaluation Window |
|---|---|---|---|
| `SLO-DQ-01` | Null-value completeness (non-nullable keys) | **< 0.5%** null rate | Per hourly micro-batch |
| `SLO-DQ-02` | Referential integrity (order-to-customer keys) | **>= 99.95%** valid foreign keys | Rolling 24 hours |
| `SLO-DQ-03` | Volume anomaly drift vs 7-day rolling median | Within **±25%** row delta | Hourly ingestion cycle |
| `SLO-DQ-04` | End-to-end table freshness availability | **99.9%** monthly (**43 minutes** error budget) | Calendar month |

## Automated Quarantine and Remediation

- When `SLO-DQ-01` or `SLO-DQ-02` breaches, the offending batch is diverted to `silver_quarantine.<table_name>` while prior valid Iceberg snapshots remain pinned for Gold dashboards.
- Volume drift exceeding **±25%** (`SLO-DQ-03`) pauses automated compaction for the affected partition and triggers a warning to `#nimbus-data-quality`.
- Freshness checks deduct downtime directly from the **43 minutes** monthly error budget (`SLO-DQ-04`). When remaining budget drops below **20%**, non-critical experimental feature pipelines freeze until reliability recovers.

```yaml
# Declarative assertion policy for Silver production tables
data_quality_slo:
  max_null_rate_pct: 0.5
  min_referential_integrity_pct: 99.95
  max_volume_delta_pct: 25
  freshness_error_budget_minutes_monthly: 43
  quarantine_schema: silver_quarantine
```

## Escalation Matrix

- **Sev-1 Quality Breach**: null rate exceeds **5.0%** or referential integrity falls below **98.0%** on regulated billing tables; page `pager:data-reliability`.
- **Sev-2 Quality Drift**: single-hour `SLO-DQ-03` volume anomaly or quarantine queue age above **4 hours**; assign triage owner during business hours.
