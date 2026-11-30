# Milestone 2 results

## Detection

| system          | split          | model            |   precision |   recall |    f1 |   auroc |   auprc |   detection_rate |   ttd_median_s |   false_alarm_rate |
|:----------------|:---------------|:-----------------|------------:|---------:|------:|--------:|--------:|-----------------:|---------------:|-------------------:|
| online-boutique | test           | 3-sigma          |       0.996 |    0.921 | 0.957 |   0.992 |   0.994 |                1 |           13   |              0.005 |
| online-boutique | test           | isolation-forest |       0.937 |    0.797 | 0.861 |   0.923 |   0.947 |                1 |           26   |              0.059 |
| online-boutique | test           | lstm-ae          |       0.947 |    0.836 | 0.888 |   0.954 |   0.965 |                1 |           13   |              0.052 |
| online-boutique | generalisation | 3-sigma          |       0.999 |    0.98  | 0.989 |   0.993 |   0.996 |                1 |           11   |              0.001 |
| online-boutique | generalisation | isolation-forest |       0.895 |    0.917 | 0.906 |   0.964 |   0.973 |                1 |           14   |              0.119 |
| online-boutique | generalisation | lstm-ae          |       0.921 |    0.979 | 0.949 |   0.989 |   0.993 |                1 |           11.5 |              0.093 |
| sock-shop       | test           | 3-sigma          |       0.995 |    0.94  | 0.967 |   0.996 |   0.997 |                1 |           10   |              0.006 |
| sock-shop       | test           | isolation-forest |       0.994 |    0.923 | 0.957 |   0.997 |   0.997 |                1 |           20   |              0.006 |
| sock-shop       | test           | lstm-ae          |       0.994 |    0.938 | 0.965 |   0.991 |   0.994 |                1 |           14   |              0.007 |
| sock-shop       | generalisation | 3-sigma          |       1     |    0.981 | 0.99  |   0.994 |   0.996 |                1 |           10   |              0     |
| sock-shop       | generalisation | isolation-forest |       0.982 |    0.729 | 0.837 |   0.975 |   0.974 |                1 |           26.5 |              0.015 |
| sock-shop       | generalisation | lstm-ae          |       0.952 |    0.981 | 0.966 |   0.991 |   0.995 |                1 |           11   |              0.055 |
| train-ticket    | test           | 3-sigma          |       1     |    0.972 | 0.986 |   0.996 |   0.998 |                1 |           12   |              0     |
| train-ticket    | test           | isolation-forest |       0.923 |    0.958 | 0.94  |   0.984 |   0.987 |                1 |           10   |              0.088 |
| train-ticket    | test           | lstm-ae          |       0.987 |    0.971 | 0.979 |   0.995 |   0.997 |                1 |           14   |              0.015 |
| train-ticket    | generalisation | 3-sigma          |       1     |    0.957 | 0.978 |   0.996 |   0.997 |                1 |            9   |              0     |
| train-ticket    | generalisation | isolation-forest |       0.871 |    0.953 | 0.91  |   0.971 |   0.977 |                1 |            6.5 |              0.157 |
| train-ticket    | generalisation | lstm-ae          |       0.919 |    0.98  | 0.949 |   0.993 |   0.995 |                1 |            6.5 |              0.096 |


## Root-cause localisation

| system          | split          | model            |   AC@1 |   AC@3 |   Avg@5 |   cases |
|:----------------|:---------------|:-----------------|-------:|-------:|--------:|--------:|
| online-boutique | test           | 3-sigma          |  0.28  |  0.8   |   0.696 |      25 |
| online-boutique | test           | isolation-forest |  0.72  |  0.92  |   0.872 |      25 |
| online-boutique | test           | lstm-ae          |  0.52  |  0.8   |   0.744 |      25 |
| online-boutique | test           | BARO (reference) |  0.4   |  0.68  |   0.664 |      25 |
| online-boutique | generalisation | 3-sigma          |  0.733 |  0.967 |   0.913 |      90 |
| online-boutique | generalisation | isolation-forest |  0.889 |  0.989 |   0.967 |      90 |
| online-boutique | generalisation | lstm-ae          |  0.767 |  1     |   0.94  |      90 |
| online-boutique | generalisation | BARO (reference) |  0.144 |  0.878 |   0.742 |      90 |
| sock-shop       | test           | 3-sigma          |  0.68  |  0.88  |   0.864 |      25 |
| sock-shop       | test           | isolation-forest |  0.8   |  0.96  |   0.912 |      25 |
| sock-shop       | test           | lstm-ae          |  0.72  |  0.8   |   0.8   |      25 |
| sock-shop       | test           | BARO (reference) |  0.72  |  0.8   |   0.824 |      25 |
| sock-shop       | generalisation | 3-sigma          |  0.656 |  0.978 |   0.896 |      90 |
| sock-shop       | generalisation | isolation-forest |  0.933 |  0.978 |   0.967 |      90 |
| sock-shop       | generalisation | lstm-ae          |  0.811 |  0.944 |   0.927 |      90 |
| sock-shop       | generalisation | BARO (reference) |  0.067 |  0.956 |   0.764 |      90 |
| train-ticket    | test           | 3-sigma          |  0.32  |  0.72  |   0.656 |      25 |
| train-ticket    | test           | isolation-forest |  0.64  |  0.88  |   0.872 |      25 |
| train-ticket    | test           | lstm-ae          |  0.44  |  0.84  |   0.744 |      25 |
| train-ticket    | test           | BARO (reference) |  0.56  |  0.68  |   0.704 |      25 |
| train-ticket    | generalisation | 3-sigma          |  0.4   |  0.611 |   0.593 |      90 |
| train-ticket    | generalisation | isolation-forest |  0.789 |  0.922 |   0.893 |      90 |
| train-ticket    | generalisation | lstm-ae          |  0.411 |  0.667 |   0.616 |      90 |
| train-ticket    | generalisation | BARO (reference) |  0.667 |  0.822 |   0.8   |      90 |



Run time: 7.57 min on x86_64
