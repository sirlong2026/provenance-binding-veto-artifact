# Post hoc control arm: finalizer without the worker draft

Reading (band fixed before execution, G = grounded-correct count of AUTH_PL_ADV_NODRAFT): **G = 39**. The extra finalizer call reproduces the gain without the draft; draft access is not required for it.

Post hoc, exploratory, unadjusted exact McNemar. Reported regardless of outcome.

| Condition | Grounded / 60 [95% CI] | Valid citations | Valid decisions | Gold coverage |
|---|---:|---:|---:|---:|
| AUTH_PL_ADV_NODRAFT | 39 [51.6, 76.9] | 58 | 54 | 0.9333 |
| VT3_PROV | 33 [41.6, 67.9] | 58 | 49 | 0.9167 |
| AUTH_NL_ADV | 40 [53.3, 78.3] | 57 | 54 | 0.9167 |
| AUTH_PL_ADV | 41 [55.0, 79.7] | 58 | 54 | 0.9500 |

| Contrast | Treat. | Ctrl. | Diff. | Discordant | Exact p |
|---|---:|---:|---:|---:|---:|
| AUTH_PL_ADV_NODRAFT_vs_VT3_PROV | 39 | 33 | +6/60 | 7 / 1 | 0.0703 |
| AUTH_PL_ADV_NODRAFT_vs_AUTH_PL_ADV | 39 | 41 | -2/60 | 1 / 3 | 0.6250 |

## Claim-level transitions

- AUTH_PL_ADV_NODRAFT_vs_VT3_PROV: 249 lost (REFUTE -> SUPPORT); 415 gained (SUPPORT -> SUPPORT); 516 gained (ABSTAIN -> REFUTE); 598 gained (ABSTAIN -> REFUTE); 743 gained (ABSTAIN -> REFUTE); 811 gained (ABSTAIN -> REFUTE); 922 gained (SUPPORT -> REFUTE); 1320 gained (ABSTAIN -> REFUTE)
- AUTH_PL_ADV_NODRAFT_vs_AUTH_PL_ADV: 249 lost (REFUTE -> SUPPORT); 598 gained (ABSTAIN -> REFUTE); 1274 lost (SUPPORT -> SUPPORT); 1303 lost (REFUTE -> ABSTAIN)

Runtime bridge passed: True (20 replayed calls, Ollama 0.40.19).

Model calls whose output was scored: 58.

Calls repeated after a transport failure, which returned no output:

- claim 533: timed out after 1814 s (kept in control_runs_attempt1.jsonl)

Model requests issued in the control arm: 59.
