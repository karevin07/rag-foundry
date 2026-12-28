---
doc_id: nim-finops-contracts
title: Restricted Internal Pricing and Vendor Contracts
category: finops
acl_tags: [finops, admin]
owner: procurement-finops
last_reviewed: 2026-11-10
status: restricted
---

# Restricted Internal Pricing and Vendor Contracts

## Confidentiality Notice

This document is **restricted** to `finops` and `admin` ACL roles. Unit pricing rates and negotiated vendor commitments must never be surfaced in public-facing answers or general engineering queries.

## Committed-Use Cloud Discounts (FY2027)

- **Primary Compute Contract (`VND-CLOUD-2027`)**: annual commitment of **$1.8M** securing a **34% discount** off on-demand ARM64 instance pricing through **2027-12-31**.
- **Object Storage Tiering Commitment**: negotiated rate of **$0.017 per GB-month** for standard hot storage and **$0.0038 per GB-month** for cold archive storage above **500 TB**.
- **Managed Kafka Cluster Discount**: **28% discount** applied on reserved broker throughput blocks up to **1.2 GB/s** aggregate ingress.

## LLM Provider Enterprise Rates

- **Batch Summarization Tier**: **$0.12 per 1M input tokens** and **$0.48 per 1M output tokens** under the private enterprise addendum (requires zero data retention enabled).
- **Renewal Review Date**: vendor renegotiation opens **90 days prior to contract expiry** (2027-10-01); Finance must benchmark at least two competing ARM64-compatible providers before signing.

## Internal Chargeback Formula

Departmental chargebacks bill shared Silver lakehouse storage at **$0.021 per GB-month** (covering raw storage plus replication and compaction overhead) and allocate central SRE support as a flat **12% platform surcharge**.
