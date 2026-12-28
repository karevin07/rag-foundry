---
doc_id: nim-gov-rbac-pii
title: RBAC and PII Data Governance Policy
category: governance
acl_tags: [public, engineering, security]
owner: data-governance
last_reviewed: 2026-10-28
status: accepted
---

# RBAC and PII Data Governance Policy

## Data Classification Levels

Every table and documentation artifact in Nimbus carries a classification label and matching `acl_tags`:

- **Public (`public`)**: architecture overviews, non-sensitive runbooks, and developer API documentation.
- **Internal Engineering (`engineering`, `sre`)**: operational diagnostics, capacity planning, and incident postmortems.
- **Restricted Security (`security`)**: cryptographic break-glass procedures, key rotation logs, and vulnerability disclosures.
- **Restricted Finance (`finops`, `admin`)**: vendor pricing tiers, committed-use contracts, and executive margin reports.

## PII Masking and Tokenization Rules

Personally Identifiable Information (PII) must never appear in cleartext outside the isolated encrypted vault zone:

- **Direct identifiers** (`email`, `phone`, `national_id`, `tax_id`): irreversibly replaced with deterministic HMAC-SHA256 tokens during Bronze-to-Silver promotion so joins remain intact without exposing raw personal values.
- **Quasi-identifiers** (`full_name`, `street_address`, `ip_address`): masked to coarse prefixes (for example, IPv4 truncated to `/24`) in Silver and Gold layers.
- **Automated scanning**: the governance pipeline inspects 100% of newly registered schemas for PII regex signatures before approving production DAG promotion.
- **Right-to-erasure requests**: deletion tickets must purge corresponding subject tokens across Bronze, Silver, and Gold partitions within **30 calendar days**.

## Role-Based Access Control (RBAC)

- Access follows **least privilege** and **deny-by-default** evaluation: an empty `acl_tags` set returns zero rows in both SQL warehouse views and RAG retrieval queries.
- Engineers receive read-only Silver access via short-lived OIDC tokens expiring after **8 hours**.
- Retrieval systems must execute ACL tag overlap filtering (`acl_tags && user_acl_tags`) **at the database layer**, never as a post-LLM prompt instruction.
- Quarterly access reviews automatically revoke unused role bindings inactive for more than **45 days**.

## Audit Logging Requirements

All queries against PII-tagged tables and restricted RAG documents emit immutable structured audit logs containing `actor_id`, `role_tags`, `resource_id`, `decision`, and `timestamp_utc`, retained for **7 years** in WORM object storage.
