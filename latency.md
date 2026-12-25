# Measured request populations

Latency fields are in ms. Memory is the benchmark’s mean peak memory in MB. A run is one full measured sweep after the stated warmups. Range statistics cover requests within each sweep. See the raw JSON in the directories named below.

## Turbo nightly workload

One L20X. Each point had eight warmups. Revisions are in execution order. Different checkout directories were used for each run.

| Rev | Load | Completed | Failed | req/s | Mean | p50 | Max | Mean queue | Memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [9227dfe18](nightly/9227dfe18/t2i1.json) | t2i1 | 20 | 0 | 1.0103 | 982.75 | 984.43 | 990.19 | 0.512 | 33646.8 |
| [9227dfe18](nightly/9227dfe18/t2i8.json) | t2i8 | 160 | 0 | 1.0251 | 7625.64 | 7781.5 | 8035.36 | 6560.71 | 33650.0 |
| [9227dfe18](nightly/9227dfe18/edit1.json) | edit1 | 20 | 0 | 0.7273 | 1365.51 | 1364.96 | 1388.93 | 0.722 | 34620.0 |
| [9227dfe18](nightly/9227dfe18/edit8.json) | edit8 | 160 | 0 | 0.7797 | 10026.98 | 10236.22 | 10345.66 | 8616.352 | 34620.0 |
| [6dc01707a](nightly/6dc01707a/t2i1.json) | t2i1 | 20 | 0 | 0.7967 | 1247.14 | 1158.36 | 1398.34 | 0.509 | 33818.8 |
| [6dc01707a](nightly/6dc01707a/t2i8.json) | t2i8 | 160 | 0 | 0.8807 | 8877.79 | 9047.7 | 9402.29 | 7662.197 | 33822.0 |
| [6dc01707a](nightly/6dc01707a/edit1.json) | edit1 | 20 | 0 | 0.6281 | 1583.22 | 1508.72 | 1728.08 | 0.462 | 35374.0 |
| [6dc01707a](nightly/6dc01707a/edit8.json) | edit8 | 160 | 0 | 0.694 | 11266.46 | 11472.98 | 11831.38 | 9701.249 | 35374.0 |
| [35d92688a](nightly/35d92688a/t2i1.json) | t2i1 | 20 | 0 | 1.0058 | 986.96 | 989.3 | 1002.54 | 0.491 | 33646.8 |
| [35d92688a](nightly/35d92688a/t2i8.json) | t2i8 | 160 | 0 | 1.0274 | 7607.88 | 7748.06 | 8119.62 | 6544.578 | 33650.0 |
| [35d92688a](nightly/35d92688a/edit1.json) | edit1 | 20 | 0 | 0.7181 | 1380.88 | 1353.83 | 1519.63 | 1.128 | 34620.0 |
| [35d92688a](nightly/35d92688a/edit8.json) | edit8 | 160 | 0 | 0.781 | 10009.27 | 10219.26 | 10339.23 | 8600.761 | 34620.0 |
| [a8c368c6d](nightly/a8c368c6d/t2i1.json) | t2i1 | 20 | 0 | 0.8597 | 1155.08 | 1155.35 | 1165.46 | 0.494 | 33818.8 |
| [a8c368c6d](nightly/a8c368c6d/t2i8.json) | t2i8 | 160 | 0 | 0.8759 | 8926.74 | 9058.71 | 9810.48 | 7700.187 | 33822.0 |
| [a8c368c6d](nightly/a8c368c6d/edit1.json) | edit1 | 20 | 0 | 0.6552 | 1516.51 | 1515.5 | 1535.13 | 0.522 | 35374.0 |
| [a8c368c6d](nightly/a8c368c6d/edit8.json) | edit8 | 160 | 0 | 0.6964 | 11227.33 | 11458.81 | 11654.08 | 9667.079 | 35374.0 |

## Turbo stage profile

One L20X. Three warmups per point. Times include the first through last timed requests only. The final column is the residual after subtracting measured stage and queue means. Client work and response encoding are not timed separately. Arithmetic may differ slightly due to rounding.

| Revision | Load | N | Mean | p50 | Max | Text | VAE encode | Diffuse | VAE decode | Queue | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [base](turbo/base/t2i1.json) | t2i1 | 6 | 1386.48 | 1320.55 | 1758.78 | 31.59 | 0 | 1234.2 | 56.55 | 0.66 | 63.47 |
| [patch](turbo/patch/t2i1.json) | t2i1 | 6 | 979.12 | 982.3 | 987.66 | 27.44 | 0 | 854.79 | 63.27 | 0.42 | 33.22 |
| [base](turbo/base/t2i8.json) | t2i8 | 24 | 8168.85 | 9458.45 | 10412.11 | 35.24 | 0 | 1100.04 | 55.91 | 6935.2 | 42.46 |
| [patch](turbo/patch/t2i8.json) | t2i8 | 24 | 6614.41 | 7762.03 | 7829.92 | 39.49 | 0 | 867.24 | 61.81 | 5605.45 | 40.42 |
| [base](turbo/base/edit1.json) | edit1 | 6 | 1619.44 | 1608.46 | 1765.45 | 68.42 | 25.1 | 1365.95 | 55.1 | 0.46 | 104.42 |
| [patch](turbo/patch/edit1.json) | edit1 | 6 | 1351.31 | 1349.45 | 1363.0 | 69.06 | 25.16 | 1095.74 | 55.96 | 0.46 | 104.93 |
| [base](turbo/base/edit8.json) | edit8 | 24 | 10324.71 | 12012.61 | 12332.04 | 73.72 | 25.17 | 1303.89 | 55.11 | 8694.86 | 171.97 |
| [patch](turbo/patch/edit8.json) | edit8 | 24 | 8907.88 | 10383.26 | 10511.63 | 73.14 | 25.19 | 1097.81 | 55.87 | 7501.52 | 154.35 |

## Standard model SP4 historical timing runs

Each row has ten requests after two warmups. Directory names are mapped to revisions in the README.

| Revision | Run | req/s | Mean | p50 | Max | Diffuse | Mean queue | Memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [93126c1ed](historical/post/bench1.json) | bench1 | 0.654 | 1527.03 | 1512.02 | 1773.94 | 1442.62 | 0.596 | 32414.0 |
| [93126c1ed](historical/post/bench2.json) | bench2 | 0.7393 | 1349.87 | 1331.21 | 1424.31 | 1294.79 | 0.509 | 32414.0 |
| [d695f4b1c](historical/pre/bench1.json) | bench1 | 1.2859 | 775.77 | 771.46 | 802.83 | 692.94 | 0.623 | 32414.0 |
| [d695f4b1c](historical/pre/bench2.json) | bench2 | 1.3663 | 729.9 | 725.07 | 754.69 | 675.87 | 0.556 | 32414.0 |
| [0255d30d9](historical/parent/bench1.json) | bench1 | 0.7357 | 1357.35 | 1343.65 | 1403.64 | 1275.28 | 0.517 | 32460.0 |
| [0255d30d9](historical/parent/bench2.json) | bench2 | 0.7591 | 1315.52 | 1307.01 | 1374.86 | 1263.74 | 0.435 | 32462.0 |
| [ae0fc4b9c](historical/control/bench1.json) | bench1 | 1.2275 | 812.33 | 795.38 | 991.51 | 719.26 | 0.498 | 32414.0 |
| [ae0fc4b9c](historical/control/bench2.json) | bench2 | 1.3241 | 753.28 | 740.31 | 835.65 | 701.15 | 0.445 | 32414.0 |
| [a8c368c6d](historical/nightly/bench1.json) | bench1 | 0.7501 | 1330.99 | 1330.6 | 1358.2 | 1247.78 | 0.56 | 32414.0 |
| [a8c368c6d](historical/nightly/bench2.json) | bench2 | 0.7703 | 1296.21 | 1288.36 | 1342.97 | 1241.61 | 0.542 | 32414.0 |
