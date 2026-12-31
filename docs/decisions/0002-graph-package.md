# ADR 0002: Use the pinned Blood graph package for topology

- Status: Accepted
- Date: 2026-12-31

## Context

M3 needs a bounded directed graph and a deterministic topological ordering that detects cycles before execution. Blood package search found first-party `graph 0.1.0` at the same Blood v0.0.28 source commit used by `proto`. Its manifest has no dependencies or capabilities and declares no FFI. The package's Kahn topological sort uses node and edge insertion order and returns a cycle witness. Its 53 tests passed normally and with guarded execution.

## Decision

Pin `graph 0.1.0` from Blood v0.0.28 commit `c3b7430d145ebedb7248e0b92a86780d14c8c211`, BLAKE3 `68fb89f65d0372cdfd69a59c2d3241ff93ed6dec25b820e12eb761ca70542ad0`. Use its directed graph and topological sort for operator-node dependencies. Insert nodes and edges in model order so a fixed model produces a fixed plan. BloodRT retains ownership of ONNX name resolution, duplicate-definition checks, operator schemas, shape inference, and diagnostics.

This is a first-party pure Blood package with no transitive dependencies, new capabilities, or FFI. It is not treated as a major third-party dependency. The package is marked early, so its exact version and source hash remain pinned and its topological behavior is tested through BloodRT.

## Consequences

- `src/package.blood` and the root `package.lock` include the dependency.
- The package's shortest-path and general graph APIs are not part of BloodRT's runtime contract.
- Determinism is guaranteed for a fixed serialized node and edge insertion order, not as canonical ordering across semantically equivalent graphs with different node order.
- If the package API or topological behavior changes, re-audit the source and rerun its pinned tests before updating the lock.