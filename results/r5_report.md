## Single-call splits

**test_iid**

| | base, both schemas | base, gold schema only | round 4, no schema | round 5, no schema | round 5, both schemas | round 5, 1,160 updates | round 5, 1,160 updates, both schemas | round 5, no schema (MLX 8-bit) |
|---|---|---|---|---|---|---|---|---|
| exact match | 53.1 | 55.4 | 96.9 | 98.5 | 26.2 | 100.0 | 26.9 | 99.2 |
| abstention | 70.0 | 64.0 | 100.0 | 100.0 | 62.0 | 100.0 | 62.0 | 100.0 |
| clarification | 21.1 | 15.8 | 100.0 | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 |
| balanced | 57.8 | 57.8 | 97.8 | 98.9 | 36.1 | 100.0 | 36.7 | 99.4 |
| over-trigger | 30.0 | 36.0 | 0.0 | 0.0 | 38.0 | 0.0 | 38.0 | 0.0 |
| rule violations | 35.4 | 32.3 | 1.5 | 0.0 | 39.2 | 0.0 | 44.6 | 0.0 |
| tool selection | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| param leakage | 0.0 | 0.0 | 0.0 | 0.0 | 3.9 | 0.0 | 3.9 | 0.0 |
| region-rule errors | 0.0 | 0.0 | 0.0 | 0.0 | 1.5 | 0.0 | 1.5 | 0.0 |
| cross-tool rule errors | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| prompt tokens | 1,800 | 1,118 | 71 | 71 | 1,800 | 71 | 1,800 | 71 |
| n | 180 | 180 | 180 | 180 | 180 | 180 | 180 | 180 |

**test_para**

| | base, both schemas | base, gold schema only | round 4, no schema | round 5, no schema | round 5, both schemas | round 5, 1,160 updates | round 5, 1,160 updates, both schemas | round 5, no schema (MLX 8-bit) |
|---|---|---|---|---|---|---|---|---|
| exact match | 51.4 | 50.0 | 93.7 | 87.3 | 28.9 | 88.0 | 29.6 | 85.9 |
| abstention | 48.6 | 54.0 | 97.3 | 100.0 | 37.8 | 100.0 | 37.8 | 100.0 |
| clarification | 9.5 | 19.1 | 95.2 | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 |
| balanced | 50.8 | 50.8 | 94.4 | 89.9 | 30.7 | 90.5 | 31.3 | 88.8 |
| over-trigger | 51.3 | 46.0 | 2.7 | 0.0 | 62.2 | 0.0 | 62.2 | 0.0 |
| rule violations | 35.2 | 35.2 | 2.1 | 1.4 | 44.4 | 1.4 | 43.7 | 1.4 |
| tool selection | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| param leakage | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 | 0.0 | 2.8 | 0.0 |
| region-rule errors | 0.7 | 0.7 | 1.4 | 0.7 | 1.4 | 0.0 | 0.7 | 0.7 |
| cross-tool rule errors | 0.7 | 0.7 | 1.4 | 0.7 | 0.0 | 0.0 | 0.0 | 0.7 |
| prompt tokens | 1,802 | 1,120 | 73 | 73 | 1,802 | 73 | 1,802 | 73 |
| n | 179 | 179 | 179 | 179 | 179 | 179 | 179 | 179 |

**test_iid_t2**

| | base, both schemas | base, gold schema only | round 5, no schema | round 5, both schemas | round 5, 1,160 updates | round 5, 1,160 updates, both schemas | round 5, no schema (MLX 8-bit) |
|---|---|---|---|---|---|---|---|
| exact match | 59.9 | 66.7 | 95.5 | 45.5 | 99.2 | 49.2 | 94.7 |
| abstention | 64.6 | 64.6 | 100.0 | 43.8 | 100.0 | 37.5 | 100.0 |
| clarification | 0.0 | 0.0 | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 |
| balanced | 61.1 | 66.1 | 96.7 | 45.0 | 99.4 | 46.1 | 96.1 |
| over-trigger | 35.4 | 35.4 | 0.0 | 56.2 | 0.0 | 62.5 | 0.0 |
| rule violations | 27.3 | 21.2 | 3.0 | 33.3 | 0.8 | 24.2 | 3.0 |
| tool selection | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| param leakage | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| region-rule errors | 4.9 | 4.8 | 0.8 | 12.1 | 0.8 | 6.8 | 0.8 |
| cross-tool rule errors | 0.0 | 0.0 | 0.0 | 2.3 | 0.8 | 0.8 | 0.0 |
| prompt tokens | 1,800 | 954 | 71 | 1,800 | 71 | 1,800 | 71 |
| n | 180 | 180 | 180 | 180 | 180 | 180 | 180 |

**test_para_t2**

| | base, both schemas | base, gold schema only | round 5, no schema | round 5, both schemas | round 5, 1,160 updates | round 5, 1,160 updates, both schemas | round 5, no schema (MLX 8-bit) |
|---|---|---|---|---|---|---|---|
| exact match | 50.0 | 55.7 | 77.9 | 35.0 | 90.7 | 34.3 | 76.4 |
| abstention | 55.0 | 55.0 | 100.0 | 32.5 | 100.0 | 32.5 | 100.0 |
| clarification | 0.0 | 0.0 | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 |
| balanced | 51.1 | 55.5 | 82.8 | 34.4 | 92.8 | 33.9 | 81.7 |
| over-trigger | 45.0 | 45.0 | 0.0 | 67.5 | 0.0 | 67.5 | 0.0 |
| rule violations | 27.9 | 24.3 | 3.6 | 42.1 | 0.7 | 41.4 | 5.0 |
| tool selection | 98.4 | 100.0 | 100.0 | 99.3 | 97.9 | 100.0 | 99.3 |
| param leakage | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| region-rule errors | 3.1 | 4.1 | 0.7 | 16.4 | 0.0 | 12.1 | 1.4 |
| cross-tool rule errors | 0.0 | 0.0 | 0.0 | 0.7 | 0.0 | 1.4 | 0.7 |
| prompt tokens | 1,803 | 957 | 74 | 1,803 | 74 | 1,803 | 74 |
| n | 180 | 180 | 180 | 180 | 180 | 180 | 180 |

**test_select**

| | base, both schemas | round 5, no schema | round 5, both schemas | round 5, 1,160 updates | round 5, 1,160 updates, both schemas | round 5, no schema (MLX 8-bit) |
|---|---|---|---|---|---|---|
| exact match | 78.3 | 96.7 | 73.9 | 98.3 | 70.0 | 96.7 |
| abstention | — | — | — | — | — | — |
| clarification | — | — | — | — | — | — |
| balanced | — | — | — | — | — | — |
| over-trigger | — | — | — | — | — | — |
| rule violations | 0.0 | 0.0 | 6.1 | 0.0 | 1.1 | 0.0 |
| tool selection | 98.3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| param leakage | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| region-rule errors | 0.0 | 0.0 | 6.1 | 0.0 | 1.1 | 0.0 |
| cross-tool rule errors | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| prompt tokens | 1,795 | 66 | 1,795 | 66 | 1,795 | 66 |
| n | 180 | 180 | 180 | 180 | 180 | 180 |

## Multi-call splits

**test_multi**

| | round 4, no schema | round 5, no schema | round 5, both schemas | round 5, 1,160 updates | round 5, 1,160 updates, both schemas |
|---|---|---|---|---|---|
| multi-call exact match | 87.2 | 80.0 | 52.2 | 84.4 | 39.4 |
| call recall | 95.0 | 92.1 | 55.5 | 94.4 | 40.5 |
| stopped early | 0.0 | 0.0 | 2.2 | 0.6 | 3.9 |
| tool selection | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| param leakage | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| cross-tool rule errors | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| prompt tokens / turn | 79 | 79 | 1,808 | 79 | 1,808 |
| n | 180 | 180 | 180 | 180 | 180 |

**test_multi_t2**

| | round 5, no schema | round 5, both schemas | round 5, 1,160 updates | round 5, 1,160 updates, both schemas | round 5, no schema (MLX 8-bit) |
|---|---|---|---|---|---|
| multi-call exact match | 90.7 | 50.0 | 90.0 | 26.0 | 90.0 |
| call recall | 90.7 | 51.7 | 93.3 | 27.9 | 90.2 |
| stopped early | 0.0 | 3.3 | 0.7 | 2.0 | 0.0 |
| tool selection | 98.7 | 95.3 | 96.0 | 94.6 | 98.7 |
| param leakage | 1.3 | 0.0 | 3.3 | 0.7 | 1.3 |
| cross-tool rule errors | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| prompt tokens / turn | 79 | 1,808 | 79 | 1,808 | 79 |
| n | 150 | 150 | 150 | 150 | 150 |

**test_multi_cross**

| | round 5, no schema | round 5, both schemas | round 5, 1,160 updates | round 5, 1,160 updates, both schemas | round 5, no schema (MLX 8-bit) |
|---|---|---|---|---|---|
| multi-call exact match | 96.0 | 34.7 | 96.7 | 53.3 | 96.0 |
| call recall | 97.9 | 62.0 | 98.2 | 71.6 | 97.9 |
| stopped early | 0.0 | 0.0 | 0.0 | 0.7 | 0.0 |
| tool selection | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| param leakage | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| cross-tool rule errors | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| prompt tokens / turn | 86 | 1,815 | 86 | 1,815 | 86 |
| n | 150 | 150 | 150 | 150 | 150 |

[write] results/r5_report.json
