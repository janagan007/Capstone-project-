# ADR 0006: Architecture-aware graph model, graph ablations and graph-aware ranking

- **Status:** Accepted
- **Date:** 2026-12-19

## Context
The research question asks whether modelling the service dependency graph improves detection and
root-cause localisation. Milestone 2 showed that the architecture-agnostic LSTM autoencoder localises
root causes poorly on the largest system (Train Ticket, 68 services), and the EDA showed that graph
neighbours of the root cause are consistently more anomalous than other services.

## Decision
1. **Model:** a graph forecasting network. A GRU (shared by all services) encodes each service's last
   60 s of its 7 metric types plus a channel-availability mask; two graph-convolution layers
   (Kipf & Welling normalisation, undirected graph with self-loops) mix each service's state with its
   neighbours'; a small head forecasts the next second from [own state, graph context]. Trained on
   normal data only. Anomaly score = forecast error (mean of the last 10 s); per-service error ranks root causes.
2. **Forecasting instead of reconstruction:** reconstruction lets each node copy itself; forecasting the
   next value makes neighbour information useful (as in GDN, Deng & Hooi 2021).
3. **Ablations with identical training:** graph = true / none (identity) / shuffled (same degrees,
   wrong topology). Only the adjacency differs, so differences are caused by the graph.
4. **Graph-aware ranking (post-hoc):** s'_i = s_i − β·max_{callee j} s_j, β tuned on validation from
   {0, .25, .5, .75, 1}. Applied to every model's per-service scores to test a second, model-free way of
   using the architecture.
5. **Leave-one-system-out:** weights are shared across nodes, so the GNN can run on an unseen system.
6. **Seeds 42, 7, 2026** for GNN and no-graph; Wilcoxon signed-rank tests with Holm correction on the
   per-case rank of the true root cause.
7. **Dense adjacency in plain PyTorch** instead of PyTorch Geometric (planned in Milestone 1): graphs have
   ≤ 68 nodes, dense products are fast, and it removes a dependency that is hard to install on Windows.

## Consequences
- The no-graph ablation is the architecture-agnostic counterpart with the same capacity, which is a fairer
  comparison than GNN vs LSTM-AE (different objective and size).
- Graph quality limits the effect: Train Ticket traces miss databases (42 of 68 services have no edge),
  Sock Shop uses the published architecture.
