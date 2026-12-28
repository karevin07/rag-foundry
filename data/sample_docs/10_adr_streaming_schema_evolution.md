---
doc_id: nim-adr-schema-evolution
title: ADR-011 Streaming Schema Evolution and Compatibility Policy
category: adr
acl_tags: [public, engineering]
owner: data-platform-core
last_reviewed: 2026-11-18
status: accepted
---

# ADR-011: Streaming Schema Evolution and Compatibility Policy

## Context

Multiple producer teams deploy independent microservices writing Avro events into shared Kafka topics consumed by the Nimbus Silver pipeline. Uncoordinated breaking field changes previously caused poison-message spikes and delayed hourly DAG completions.

## Options Considered

### Option A: `BACKWARD` (Single-Version Check)

- Permits deleting fields and adding optional fields with defaults against only the immediate previous schema version.
- Misses regressions when downstream replay jobs read partitions spanning multiple historical schema versions.

### Option B: `FULL_TRANSITIVE`

- Enforces both backward and forward compatibility across all historical versions.
- Prevents rapid field deprecation in fast-moving analytical topics where producers upgrade before consumers.

### Option C: `BACKWARD_TRANSITIVE` (Chosen)

- Guarantees that updated Silver consumers can safely deserialize every historical Bronze event ever written to the topic across all prior schema versions.
- Allows additive nullable fields with explicit defaults while rejecting destructive mutations immediately at CI registration time.

## Decision

All production Kafka topics enforce **`BACKWARD_TRANSITIVE`** compatibility inside the Nimbus Schema Registry. CI pipelines reject breaking registrations with error code **`NIM-SCH-4091`**, including:

- Dropping a required field without completing a **14-day dual-write deprecation** window.
- Narrowing numeric types (for example, `long` to `int` or `double` to `float`).
- Changing an existing field name without issuing a versioned alias topic.

```bash
# Validate candidate Avro schema evolution before opening a pull request
nimbus-schema verify \
  --subject events.orders-value \
  --file schemas/orders_v12.avsc \
  --mode backward-transitive
```

## Deprecation Workflow

1. Add the replacement field as nullable with a safe default value (`null` or empty array).
2. Dual-write both legacy and replacement fields for at least **14 calendar days**.
3. Confirm zero downstream readers remain via registry consumer lineage logs, then mark the legacy field deprecated in metadata.
4. Keep historical field definitions intact in Bronze archive readers so replays older than 30 days succeed without schema mismatch errors.
