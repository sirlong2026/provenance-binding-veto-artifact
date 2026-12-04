# A+C v2 Downstream Mechanism Report

Decision: **REVIEW_V2_DOWNSTREAM_BEFORE_STAGE2**

Stage 2 remains unauthorized. Exact McNemar p-values are unadjusted; the 60-claim v2 downstream analysis is exploratory.
Primary denominators include dependency-blocked claims; repeat rows are excluded.

## Condition summary

| Condition | n | Grounded correct | Coverage | Unsupported rate | Direct tokens |
|---|---:|---:|---:|---:|---:|
| VT0_NATIVE | 60 | 29 | 0.7967 | 0.1698 | 0 |
| VT1_CURRENT_LEDGER | 60 | 34 | 0.8500 | 0.0962 | 36812 |
| VT2_NO_PROV | 60 | 34 | 0.8833 | 0.0962 | 36102 |
| VT3_PROV | 60 | 33 | 0.9167 | 0.0612 | 51701 |
| VT4_RESTORED | 60 | 34 | 0.9167 | 0.0526 | 125214 |
| AUTH_NL_ADV | 60 | 40 | 0.9167 | 0.0370 | 114714 |
| AUTH_NL_VETO | 60 | 35 | 0.9333 | 0.0408 | 113946 |
| AUTH_PL_ADV | 60 | 41 | 0.9500 | 0.0185 | 143742 |
| AUTH_PL_VETO | 60 | 35 | 0.9500 | 0.0204 | 143266 |

## Primary contrasts

- VT3_PROV_vs_VT2_NO_PROV: n=60, treatment=33, control=34, difference=-0.0167, exact p=1.0000.
- AUTH_PL_VETO_vs_AUTH_PL_ADV: n=60, treatment=35, control=41, difference=-0.1000, exact p=0.0312.
- AUTH_NL_VETO_vs_AUTH_NL_ADV: n=60, treatment=35, control=40, difference=-0.0833, exact p=0.1250.

## Conditional provenance-convertible contrasts

Diagnostic only; primary contrasts retain all 60 claims.
- VT3_PROV_vs_VT2_NO_PROV: n=58, treatment=33, control=34, difference=-0.0172, exact p=1.0000.
- AUTH_PL_VETO_vs_AUTH_PL_ADV: n=58, treatment=35, control=41, difference=-0.1034, exact p=0.0312.
- AUTH_NL_VETO_vs_AUTH_NL_ADV: n=58, treatment=35, control=40, difference=-0.0862, exact p=0.1250.

## Secondary transport contrasts

- VT1_CURRENT_LEDGER_vs_VT0_NATIVE: n=60, treatment=34, control=29, difference=0.0833, exact p=0.4049.
- VT2_NO_PROV_vs_VT1_CURRENT_LEDGER: n=60, treatment=34, control=34, difference=0.0000, exact p=1.0000.
- VT4_RESTORED_vs_VT3_PROV: n=60, treatment=34, control=33, difference=0.0167, exact p=1.0000.
- VT4_RESTORED_vs_VT0_NATIVE: n=60, treatment=34, control=29, difference=0.0833, exact p=0.3323.

## Authority ledger contrasts

- AUTH_PL_ADV_vs_AUTH_NL_ADV: n=60, treatment=41, control=40, difference=0.0167, exact p=1.0000.
- AUTH_PL_VETO_vs_AUTH_NL_VETO: n=60, treatment=35, control=35, difference=0.0000, exact p=1.0000.
- Descriptive difference-in-differences: -0.0167.

## Verdict transport failures relative to VT0

- VT1_CURRENT_LEDGER: 16/60 (0.2667).
- VT2_NO_PROV: 18/60 (0.3000).
- VT3_PROV: 19/60 (0.3167).
- VT4_RESTORED: 12/60 (0.2000).

## Repeat noise

- AUTH_NL_ADV: valid pairs 20/20; verdict disagreement 0/20 (0.0000); citation disagreement 0/20.
- AUTH_NL_VETO: valid pairs 20/20; verdict disagreement 0/20 (0.0000); citation disagreement 0/20.
- AUTH_PL_ADV: valid pairs 20/20; verdict disagreement 0/20 (0.0000); citation disagreement 0/20.
- AUTH_PL_VETO: valid pairs 20/20; verdict disagreement 0/20 (0.0000); citation disagreement 0/20.

## Integrity and accounting

- complete: True.
- expected_counts: {'canonical': 60, 'transport': 300, 'authority': 240, 'noise': 80}.
- actual_valid_outputs: {'canonical': 58, 'transport': 292, 'authority': 232, 'noise': 80}.
- retryable_remaining: {'canonical': 0, 'transport': 0, 'authority': 0, 'noise': 0}.
- new_downstream_model_calls: 544.
- noise_claim_ids: [48, 143, 183, 185, 239, 385, 589, 598, 692, 721, 759, 793, 873, 993, 1012, 1180, 1187, 1274, 1337, 1352].
- canonical_reuse_verified: True.
- dependent_input_hashes_verified: True.
- repeat_isolation_verified: True.
- veto_enforcement_verified: True.
- blind_prompt_contract_verified: True.
- New downstream model calls: 544.
- New downstream tokens: 943389.
- Invalid-record classification:
  - VT0_NATIVE: invalid=0, dependency-blocked=0, transport-request-failed=0, model-output-invalid=0, other-no-call=0.
  - VT1_CURRENT_LEDGER: invalid=2, dependency-blocked=2, transport-request-failed=0, model-output-invalid=0, other-no-call=0.
  - VT2_NO_PROV: invalid=2, dependency-blocked=2, transport-request-failed=0, model-output-invalid=0, other-no-call=0.
  - VT3_PROV: invalid=2, dependency-blocked=2, transport-request-failed=0, model-output-invalid=0, other-no-call=0.
  - VT4_RESTORED: invalid=2, dependency-blocked=2, transport-request-failed=0, model-output-invalid=0, other-no-call=0.
  - AUTH_NL_ADV: invalid=2, dependency-blocked=2, transport-request-failed=0, model-output-invalid=0, other-no-call=0.
  - AUTH_NL_VETO: invalid=2, dependency-blocked=2, transport-request-failed=0, model-output-invalid=0, other-no-call=0.
  - AUTH_PL_ADV: invalid=2, dependency-blocked=2, transport-request-failed=0, model-output-invalid=0, other-no-call=0.
  - AUTH_PL_VETO: invalid=2, dependency-blocked=2, transport-request-failed=0, model-output-invalid=0, other-no-call=0.
  - AUTH_NL_ADV__repeat: invalid=0, dependency-blocked=0, transport-request-failed=0, model-output-invalid=0, other-no-call=0.
  - AUTH_NL_VETO__repeat: invalid=0, dependency-blocked=0, transport-request-failed=0, model-output-invalid=0, other-no-call=0.
  - AUTH_PL_ADV__repeat: invalid=0, dependency-blocked=0, transport-request-failed=0, model-output-invalid=0, other-no-call=0.
  - AUTH_PL_VETO__repeat: invalid=0, dependency-blocked=0, transport-request-failed=0, model-output-invalid=0, other-no-call=0.
