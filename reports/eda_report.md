# Exploratory Data Analysis — RCAEval

## 1. Dataset overview

| dataset   |   cpu |   delay |   disk |   loss |   mem |   socket |
|:----------|------:|--------:|-------:|-------:|------:|---------:|
| RE1-OB    |    25 |      25 |     25 |     25 |    25 |        0 |
| RE1-SS    |    25 |      25 |     25 |     25 |    25 |        0 |
| RE1-TT    |    25 |      25 |     25 |     25 |    25 |        0 |
| RE2-OB    |    15 |      15 |     15 |     15 |    15 |       15 |
| RE2-SS    |    15 |      15 |     15 |     15 |    15 |       15 |
| RE2-TT    |    15 |      15 |     15 |     15 |    15 |       15 |


**Split sizes (by case):**

| split          |   count |
|:---------------|--------:|
| generalisation |     270 |
| train          |     225 |
| val            |      75 |
| test           |      75 |


## 2. Metric inventory

| dataset   |   services (min) |   services (max) |   channels (min) |   channels (max) |   unmapped (min) |   unmapped (max) |
|:----------|-----------------:|-----------------:|-----------------:|-----------------:|-----------------:|-----------------:|
| RE1-OB    |               12 |               14 |               34 |               47 |                0 |                0 |
| RE1-SS    |               15 |               16 |               44 |               52 |                0 |                0 |
| RE1-TT    |               64 |               64 |              162 |              189 |                0 |                0 |
| RE2-OB    |               11 |               12 |               45 |               57 |                0 |                0 |
| RE2-SS    |               15 |               15 |               53 |               68 |                0 |                0 |
| RE2-TT    |               68 |               68 |              275 |              308 |                0 |                0 |


Metrics with no recognised type (kept for the Isolation Forest, excluded from the service tensor): 0. Examples: none

## 3. Fault signatures (root-cause service, mean |slog z| after injection)

| fault   |   cpu |   disk |   error |   latency |   mem |   net |   workload |
|:--------|------:|-------:|--------:|----------:|------:|------:|-----------:|
| cpu     |  4.48 |   0.62 |    0.42 |      3.24 |  3.04 |  2.99 |       0.56 |
| delay   |  0.83 |   0.66 |    0.17 |      5.43 |  1.28 |  2.86 |       0.67 |
| disk    |  3.98 |  13.4  |    4.5  |      3.36 |  4.03 |  2.65 |       0.6  |
| loss    |  0.92 |   0.7  |    1.2  |      4.86 |  1.64 |  2.91 |       0.81 |
| mem     |  4.21 |   6.18 |    4.32 |      5.12 |  6.73 |  3.44 |       0.73 |
| socket  |  3.94 |   0.73 |  nan    |      4.2  |  3.56 |  4.97 |       0.57 |


## 4. Is the root cause the most anomalous service? (naive magnitude ranking)

This is a *diagnostic*, not a model result: it shows how hard each fault type is.


|                               |   top1 |   top3 |
|:------------------------------|-------:|-------:|
| ('online-boutique', 'cpu')    |   0.98 |   1    |
| ('online-boutique', 'delay')  |   0.48 |   0.72 |
| ('online-boutique', 'disk')   |   0.9  |   0.98 |
| ('online-boutique', 'loss')   |   0.55 |   0.75 |
| ('online-boutique', 'mem')    |   0.95 |   1    |
| ('online-boutique', 'socket') |   1    |   1    |
| ('sock-shop', 'cpu')          |   0.98 |   1    |
| ('sock-shop', 'delay')        |   0.62 |   0.8  |
| ('sock-shop', 'disk')         |   0.98 |   1    |
| ('sock-shop', 'loss')         |   0.7  |   0.92 |
| ('sock-shop', 'mem')          |   0.98 |   1    |
| ('sock-shop', 'socket')       |   0.8  |   1    |
| ('train-ticket', 'cpu')       |   0.65 |   0.92 |
| ('train-ticket', 'delay')     |   0.22 |   0.68 |
| ('train-ticket', 'disk')      |   0.95 |   1    |
| ('train-ticket', 'loss')      |   0.32 |   0.65 |
| ('train-ticket', 'mem')       |   0.9  |   1    |
| ('train-ticket', 'socket')    |   0.33 |   0.87 |


## 5. Failure propagation along the service graph

Mean anomaly score of services directly connected to the root cause vs. the rest. If neighbours are consistently higher, the graph carries useful signal for the GNN.


|                               |   neighbours |   non_neighbours |
|:------------------------------|-------------:|-----------------:|
| ('online-boutique', 'cpu')    |         1.19 |             0.92 |
| ('online-boutique', 'delay')  |         2.64 |             0.98 |
| ('online-boutique', 'disk')   |         1.67 |             1.08 |
| ('online-boutique', 'loss')   |         2.46 |             1.3  |
| ('online-boutique', 'mem')    |         2.82 |             1.32 |
| ('online-boutique', 'socket') |         1.65 |             0.84 |
| ('sock-shop', 'cpu')          |         1.76 |             1.16 |
| ('sock-shop', 'delay')        |         3.4  |             1.17 |
| ('sock-shop', 'disk')         |         1.96 |             1.26 |
| ('sock-shop', 'loss')         |         3.26 |             1.21 |
| ('sock-shop', 'mem')          |         2.89 |             1.48 |
| ('sock-shop', 'socket')       |         2.68 |             1.14 |
| ('train-ticket', 'cpu')       |         1.59 |             1.04 |
| ('train-ticket', 'delay')     |         4.13 |             1.12 |
| ('train-ticket', 'disk')      |         1.34 |             1.03 |
| ('train-ticket', 'loss')      |         2.49 |             1.05 |
| ('train-ticket', 'mem')       |         2.63 |             1.42 |
| ('train-ticket', 'socket')    |         2.06 |             1.06 |


## 6. Example case

![example](figures/06_example_case.png)
