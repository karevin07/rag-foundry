---
doc_id: nim-finops-guardrails
title: FinOps Cost Guardrails and Query Budgets
category: finops
acl_tags: [public, engineering, finops]
owner: finops-engineering
last_reviewed: 2026-11-05
status: accepted
---

# FinOps Cost Guardrails and Query Budgets

## Purpose

Nimbus enforces automated spending guardrails across cloud compute, LLM inference, and object storage so runaway ad-hoc queries or misconfigured backfill DAGs cannot exhaust monthly departmental budgets.

## Automated Budget Thresholds

Each team namespace configures a monthly budget envelope tracked every 15 minutes:

- **70% monthly spend**: automated warning posted to the team Slack channel with top 5 cost-driving jobs.
- **85% monthly spend**: non-essential exploratory notebooks and unscheduled backfills require team-lead approval.
- **95% monthly spend**: automatic throttling caps ad-hoc SQL concurrency to **2 queries per user** and routes non-critical RAG workflows to lower-cost models.
- **100% hard cap**: non-production clusters auto-suspend; production ingestion and SLA pipelines continue running under a protected override budget.

## Compute and Query Guardrails

```yaml
# Default FinOps policy applied to analytical compute pools
query_guardrails:
  ad_hoc_timeout_seconds: 120
  max_bytes_scanned_per_query_gb: 250
  auto_suspend_idle_minutes: 10
  require_cost_center_tag: true
  allow_cross_region_egress: false
```

- Every workload must attach `cost_center`, `environment`, and `owner` tags; untagged clusters are flagged within **24 hours** and quarantined after **72 hours**.
- **RAG and LLM cost controls**:
  - Track `prompt_tokens`, `completion_tokens`, and `estimated_cost_usd` in `query_traces` for every request.
  - Default interactive chat to low-cost tier models (`gpt-4o-mini` or `gemini-2.0-flash`) and reserve frontier reasoning models for explicitly flagged batch tasks.
  - Enforce **max 1 query rewrite retry** in Corrective RAG so worst-case token spend per query is strictly bounded.

## Idle Resource Reclamation

- Object-storage lifecycle rules automatically delete incomplete multipart uploads after **3 days** and downgrade Bronze payloads older than **90 days** to archive tier.
- Unused staging tables with zero reads over **60 consecutive days** enter a 14-day soft-delete quarantine before permanent purge.
