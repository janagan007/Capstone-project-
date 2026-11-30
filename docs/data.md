# Data card — RCAEval

| Item | Value |
|---|---|
| Source | RCAEval benchmark, Pham et al., WWW 2025 Companion. Zenodo record 14590730, DOI 10.5281/zenodo.14590730 |
| Licence | See the Zenodo record / RCAEval repository |
| Used | RE1-OB, RE1-SS, RE1-TT (main: train/val/test); RE2-OB, RE2-SS, RE2-TT (generalisation test; traces for the graph) |
| Not used | RE3 (code-level faults, out of scope) |
| Personal data | None — synthetic telemetry from benchmark systems |
| Integrity | `data/checksums.json` (MD5 checked against Zenodo, SHA-256 recorded) |

## Layout after `scripts/download_data.py`
```
data/raw/RE1/RE1-OB/<service>_<fault>/<rep>/data.csv | simple_data.csv
data/raw/RE1/RE1-OB/<service>_<fault>/<rep>/inject_time.txt
data/raw/RE2/RE2-OB/<service>_<fault>/<rep>/simple_metrics.csv, traces.csv
```

## Cases
| Suite | Systems | Cases | Faults |
|---|---|---|---|
| RE1 | OB, SS, TT | 3 × 125 = 375 | cpu, mem, disk, delay, loss |
| RE2 | OB, SS, TT | 3 × 90 = 270 | + socket |

## Service graph
| System | Source |
|---|---|
| Online Boutique | RE2 traces (caller → callee), cross-checked with `configs/topologies/online-boutique.json` |
| Train Ticket | RE2 traces |
| Sock Shop | `configs/topologies/sock-shop.json` (RCAEval has no Sock Shop traces) |
