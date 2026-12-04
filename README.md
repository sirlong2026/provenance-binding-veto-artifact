# Reproduction artifact

Artifact for *Provenance-Linked Evidence and Binding Veto: Auditability Gains
Without Grounded-Correctness Gains* (T8).

## Contents

- `configs/` — frozen protocols, prompts, conditions, model and restart policy.
- `scripts/` — runner, scoring, attribution, power and audit scripts.
- `tests/` — 156 tests plus 12 subtests.
- `results/ac_v2/downstream/` — score table, summary, integrity checks and report.
- `results/supplement/` — exact power analysis, 20-claim citation audit summary,
  and the reproduction check record.
- `paper/` — the manuscript source, bibliography and figure sources.

## Scope and limitations

The score table, integrity checks, report and attribution records have been
recomputed from the frozen run files and matched byte for byte. The frozen run
files themselves contain SciFact-derived evidence text and are **not** included
in this package; their redistribution requires a separate rights review. Under
Python 3.13 with SciPy, PyYAML and jsonschema, all 156 tests and 12 subtests
pass, and re-scoring from the frozen runs reproduces the released score and
integrity files byte for byte. Clopper--Pearson bounds in the summary can differ
in the last floating-point digit across SciPy versions; the differences are at
the 1e-16 level and do not affect any reported figure.

## Recomputation

```
python -m pytest -q
python -m scripts.power_mcnemar_exact
python -m scripts.score_ac_v2_downstream --run-dir <path/to/frozen/runs>
```

`<path/to/frozen/runs>` must contain `transport_runs.jsonl`,
`authority_runs.jsonl`, `noise_runs.jsonl` and `run_metadata.json`.

## DOI

This artifact is archived at <https://doi.org/10.5281/zenodo.24828281>
(Zenodo record <https://zenodo.org/records/24828281>, version `V1.001`).

## License

Released under the Creative Commons Attribution 4.0 International License
(CC BY 4.0); see `LICENSE` for the full legal code and
<https://creativecommons.org/licenses/by/4.0/> for a human-readable summary.
This matches the license recorded for the Zenodo archive.

Attribution: Wensheng Huang, *Provenance-Linked Evidence and Binding Veto:
Auditability Gains Without Grounded-Correctness Gains*, DOI
`10.5281/zenodo.24828281`. Please indicate whether changes were made.
