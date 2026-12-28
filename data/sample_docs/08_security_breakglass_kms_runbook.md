---
doc_id: nim-sec-breakglass
title: Restricted Break-Glass KMS Key Custody Runbook
category: security
acl_tags: [security, sre]
owner: security-engineering
last_reviewed: 2026-11-12
status: restricted
---

# Restricted Break-Glass KMS Key Custody Runbook

## Access Warning

This runbook is **restricted** to personnel holding `security` or `sre` ACL tags. Unauthorized disclosure of break-glass quorum parameters or emergency rotation paths violates Nimbus Security Standard SS-14.

## Quorum Approval Protocol

Emergency access to the production KMS master decryption key (`kms-prod-vault-01`) requires **dual-custody approval**:

- **Quorum requirement**: **2-of-3** designated security custodians must independently approve the hardware-signed ticket before the vault releases a session credential.
- **Maximum session TTL**: **45 minutes** (hard-enforced by the STS token broker; extensions require a fresh quorum vote).
- **Mandatory ticket reference**: every break-glass invocation must attach an active Sev-1 incident ID and automated Slack audit notification to `#sec-breakglass-audit`.

## Emergency Key Rotation Procedure

1. Freeze automated secret distribution jobs in the affected environment.
2. Generate a new envelope key version inside the primary HSM cluster (`hsm-rot-2026`).
3. Re-wrap active data encryption keys (DEKs) for PII tokenization vaults within **4 hours** of confirmed key exposure.
4. Revoke all ephemeral credentials issued prior to the incident timestamp and rotate the `kms-breakglass-recovery` shard shares within **24 hours**.

## Post-Use Audit Review

Within **1 business day** of every break-glass activation, the Security Engineering lead completes an independent log review verifying that executed commands strictly matched the declared incident scope. Findings are archived to the immutable **7-year** compliance ledger.
