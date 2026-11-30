# ADR 0002: One shared service-tensor input for all models

- **Status:** Accepted
- **Date:** 2026-11-29

## Context
The research question compares an architecture-aware model (GNN) with architecture-agnostic ones (3-sigma, Isolation Forest, LSTM autoencoder). A fair comparison requires that the models differ only in whether they use the service graph, not in what data they see. Raw RCAEval cases have 49–376 metric columns, and the column set varies between cases of the same system.

## Decision
Every case is converted to a tensor **[T, S, K]**: time × service × metric type, with K = 7 canonical types (cpu, mem, latency, workload, error, disk, net). Several raw metrics of the same service and type are averaged. Each system has a fixed service vocabulary (`vocab.json`); services missing from a case are zero-filled with `mask = False`.

- 3-sigma and Isolation Forest: use the tensor flattened (Isolation Forest may also use the full wide table as an extra variant).
- LSTM autoencoder: input S·K features per time step.
- GNN: S nodes with K features each, plus the adjacency matrix.

## Alternatives considered
- *Raw wide table per model*: simplest, but the GNN needs node-level features, so the inputs would differ and the ablation would be confounded.
- *Per-metric graph nodes*: finer, but RCAEval's ground truth is service-level and the trace graph is service-level.

## Consequences
- The "graph removed" ablation is clean: same tensor, adjacency replaced by the identity.
- Averaging can dilute a signal when a service has several metrics of one type; unmapped metric names are logged in `preprocess_report.json` and reviewed in EDA.
- The GNN's weights are shared across nodes, so it can be tested on an unseen system (leave-one-system-out); the LSTM autoencoder cannot, because its input size depends on S.
