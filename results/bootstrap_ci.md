95% bootstrap CIs, 10,000 resamples over items, seed 20261108

| quantity | value | 95% CI | n |
|---|---|---|---|
| R4 none test_iid EM | 96.9 | [93.6, 99.3] | 180 |
| R4 none test_para EM | 93.7 | [89.3, 97.3] | 179 |
| R4 none test_para abstention | 97.3 | [90.9, 100.0] | 179 |
| R4 none test_multi EM | 87.2 | [82.2, 91.7] | 180 |
| base full test_multi stopped early | 23.3 | [17.2, 29.4] | 180 |
| R5 none test_select EM | 96.7 | [93.9, 98.9] | 180 |
| R5 none test_select tool selection | 100.0 | [100.0, 100.0] | 180 |
| R5 none test_iid_t2 EM | 95.5 | [91.5, 98.5] | 180 |
| R5 none test_para_t2 EM | 77.9 | [70.8, 84.4] | 180 |
| R5 none test_multi_cross EM | 96.0 | [92.7, 98.7] | 150 |

| paired difference (B - A) | diff | 95% CI | n pairs |
|---|---|---|---|
| R4 none vs base full, test_para EM | +43.7 | [+34.8, +52.5] * | 179 |
| R4 none vs base full, test_multi EM | +26.1 | [+18.3, +33.9] * | 180 |
| C1: R5 vs R4 (none), test_iid EM | +1.5 | [-1.5, +4.7] | 180 |
| C1: R5 vs R4 (none), test_para EM | -6.3 | [-11.4, -1.5] * | 179 |
| C1: R5 vs R4 (none), test_multi EM | -7.2 | [-13.3, -1.1] * | 180 |
| C3: R5 none vs base gold-schema, test_iid EM | +43.1 | [+34.3, +51.9] * | 180 |
| C3: R5 none vs base gold-schema, test_para EM | +37.3 | [+28.3, +46.0] * | 179 |
| C3: R5 none vs base gold-schema, test_iid_t2 EM | +28.8 | [+20.7, +37.1] * | 180 |
| C3: R5 none vs base gold-schema, test_para_t2 EM | +22.1 | [+13.0, +31.4] * | 180 |
| engine: vLLM bf16 vs MLX 8-bit, test_para EM | +1.4 | [+0.0, +3.6] | 179 |
| engine: vLLM bf16 vs MLX 8-bit, test_para_t2 EM | +1.4 | [+0.0, +3.6] | 180 |
| control vs R4 (none), test_para EM | -5.6 | [-11.5, +0.0] | 179 |
| control vs R4 (none), test_multi EM | -2.8 | [-8.9, +3.3] | 180 |
| control vs R5 (none), test_para EM | +0.7 | [-5.0, +6.5] | 179 |
| control vs R5 (none), test_multi EM | +4.4 | [+0.6, +8.3] * | 180 |
| control vs R5 (none), test_para_t2 EM | +12.9 | [+6.4, +19.6] * | 180 |

* interval excludes zero
[write] results/bootstrap_ci.json
