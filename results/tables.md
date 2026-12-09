### test_iid

| Metric | base / full | base / none | base / schema_only | ft / full | ft / none |
|---|---|---|---|---|---|
| Call rate | 96.9 | 0.0 | 100.0 | 71.3 | 100.0 |
| Call validity (schema+rules) | 69.8 | 0.0 | 69.0 | 18.6 | 100.0 |
| Exact argument match | 56.6 | 0.0 | 56.6 | 1.6 | 96.9 |
|   ...on positive items | 96.0 | 0.0 | 96.0 | 1.3 | 97.4 |
|   ...on repair items | 0.0 | 0.0 | 0.0 | 1.9 | 96.2 |
| Per-field argument accuracy | 90.3 | 0.0 | 92.9 | 48.3 | 99.7 |
| Rule violation rate | 27.1 | 0.0 | 31.0 | 52.7 | 0.0 |
| Abstention accuracy | 64.7 | 100.0 | 60.8 | 100.0 | 100.0 |
| Over-trigger rate | 35.3 | 0.0 | 39.2 | 0.0 | 0.0 |
|   ...on near-miss negatives | 12.5 | 0.0 | 6.2 | 0.0 | 0.0 |
|   ...on general negatives | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Clarification accuracy (R3) | 15.8 | 100.0 | 0.0 | 100.0 | 100.0 |
| Balanced task score | 58.9 | 28.3 | 57.8 | 29.4 | 97.8 |
| Mean prompt tokens | 1,116 | 69 | 940 | 1,116 | 69 |
| n | 180 | 180 | 180 | 180 | 180 |

### test_para

| Metric | base / full | base / none | base / schema_only | ft / full | ft / none |
|---|---|---|---|---|---|
| Call rate | 95.8 | 0.0 | 100.0 | 43.0 | 100.0 |
| Call validity (schema+rules) | 60.6 | 0.0 | 58.5 | 4.2 | 77.5 |
| Exact argument match | 50.0 | 0.0 | 46.5 | 0.0 | 53.5 |
|   ...on positive items | 89.7 | 0.0 | 84.6 | 0.0 | 56.4 |
|   ...on repair items | 1.6 | 0.0 | 0.0 | 0.0 | 50.0 |
| Per-field argument accuracy | 88.3 | 0.0 | 91.5 | 26.7 | 93.4 |
| Rule violation rate | 35.2 | 0.0 | 41.5 | 38.7 | 1.4 |
| Abstention accuracy | 54.0 | 100.0 | 43.2 | 100.0 | 100.0 |
| Over-trigger rate | 46.0 | 0.0 | 56.8 | 0.0 | 0.0 |
|   ...on near-miss negatives | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
|   ...on general negatives | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Clarification accuracy (R3) | 19.1 | 100.0 | 0.0 | 100.0 | 100.0 |
| Balanced task score | 50.8 | 20.7 | 45.8 | 20.7 | 63.1 |
| Mean prompt tokens | 1,120 | 73 | 944 | 1,120 | 73 |
| n | 179 | 179 | 179 | 179 | 179 |
