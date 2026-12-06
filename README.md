# Reproduction artifact

Artifact for *Provenance-Linked Evidence and Binding Veto: Auditability Gains
Without Detectable Grounded-Correctness Gains* (T8).

## Contents

- `configs/` — frozen protocols, prompts, conditions, model and restart policy,
  and the authorization record and prompt of the post hoc control arm.
- `scripts/` — runner, scoring, attribution, power and audit scripts; the
  control-arm runner and scorer; and tools that rebuild and check the evidence
  pool, measure inter-rater agreement, and check files for SciFact text.
- `tests/` — 201 tests plus 18 subtests; 20 of the tests read the frozen run
  records and are skipped where those records are absent.
- `results/ac_v2/downstream/` — score table, summary, integrity checks and report.
- `results/ac_v2/pilot/gate.json` — the engineering-gate record of the pilot
  rerun: rates over the 60 claims and the decision.
- `results/ac_v3_control/` — summary, score table and report of the post hoc
  control arm, with the runtime bridge result and the run metadata.
- `results/supplement/` — exact power analysis, 20-claim citation audit summary,
  and the reproduction check record.
- `paper/` — the manuscript source, bibliography and figure sources. The source
  here is version 14; the submitted manuscript adds the control arm described
  below and carries the title above.

## Scope and limitations

The score table, integrity checks, report and attribution records have been
recomputed from the frozen run files and matched byte for byte. The frozen run
files themselves contain SciFact-derived evidence text and are **not** included
in this package; their redistribution requires a separate rights review. On a
clean clone, `python -m pytest -q` passes 181 tests and 12 subtests and skips
the 20 tests that read the frozen run records; with those records in place it
passes all 201 tests and 18 subtests. Re-scoring from the frozen runs reproduces
the released score and integrity files byte for byte. Clopper--Pearson bounds in
the summary can differ in the last floating-point digit across SciPy versions;
the differences are at the 1e-16 level and do not affect any reported figure.

## The post hoc control arm

The study's one positive contrast was observed after the frozen runs: an
advisory finalizer with access to the worker draft raised grounded correctness
from 33 to 41 of 60 claims. That finalizer both adds a model call and sees the
draft, so the frozen arms could not tell the two apart. `AUTH_PL_ADV_NODRAFT`
repeats that arm with the draft withheld and nothing else changed. Its analysis
plan, its two contrasts and the bands used to read its result were fixed and
hashed in `configs/ac_v3_control_authorization.json` before any call was made.

The arm ran once, under a later inference server build than the frozen arms.
Before it ran, the 20 frozen finalizer calls of the repeat control set were
replayed, and every verdict and citation was reproduced. The arm made 58 calls
whose outputs were scored; one further call timed out in transport without
returning an output and was repeated. With the bridge, 79 requests were made.

| Contrast | Grounded correct | Discordant pairs | Exact p |
|---|---|---|---|
| `AUTH_PL_ADV_NODRAFT` against `VT3_PROV` | 39 against 33 | 7 against 1 | 0.0703 |
| `AUTH_PL_ADV_NODRAFT` against `AUTH_PL_ADV` | 39 against 41 | 1 against 3 | 0.6250 |

The reading fixed before the run for a count of 39 or more: the extra finalizer
call reproduces the gain without the draft; draft access is not required for
it. The count lies at the lower edge of that band, and neither contrast reaches
the two-sided 5% level. The arm is post hoc, exploratory and single-run.

## Recomputation

```
python -m pytest -q
python -m scripts.power_mcnemar_exact
python -m scripts.score_ac_v2_downstream --run-dir <path/to/frozen/runs>
python -m scripts.score_ac_v3_control --output-dir <path/to/control/runs>
```

`<path/to/frozen/runs>` must contain `transport_runs.jsonl`,
`authority_runs.jsonl`, `noise_runs.jsonl` and `run_metadata.json`.
`<path/to/control/runs>` must contain `control_runs.jsonl`,
`control_run_metadata.json`, `bridge_runs.jsonl` and `bridge_result.json`. The
control scorer also reads the frozen manifests, the SciFact files and the frozen
run records from the project tree it is run in, and it makes no model calls.

## Rebuilding the evidence pool

The manifests that define the claim splits and evidence pools carry SciFact
text and are not redistributed. `scripts/build_manifest.py` rebuilds them from
the official SciFact release. It needs the embedding model
`sentence-transformers/all-MiniLM-L6-v2`, snapshot
`c9745ed1d9f207416be6d2e6f8de32d1f16199bf`:

```
python -m scripts.build_manifest --data-dir <scifact>/data --output-dir <rebuilt> \
    --embedding-model <model snapshot directory>
python -m scripts.verify_manifest_rebuild <rebuilt> --expect \
    sample_manifest.csv=32778a3fc3573df0b795c78d9efe3072e4f9dafe29525672f12d09b2c14904fd \
    sample_manifest.csv.structural=cb68ef24a14a4438c33d4fdea5d2d801ccac43923c67287c3682c73bfaad1644 \
    evidence_manifest.csv=cdd84c50fd7997b0a17bfe5ae06d910a7ef8f53d967ec0f77559cae58a886226 \
    evidence_manifest.csv.structural=e68b0235985fb8af62fa10b29663f7a7183f209bc2563ada2743f419ed8b761c
```

Two digests are published for each file. The first is the SHA-256 of the whole
file; it matches only where the embedding similarities are printed with the same
digits. The second covers the columns that decide a split or an evidence pool,
with the similarity column left out; it matches wherever the selection is the
same. On the machine of the frozen runs (Python 3.14.3, sentence-transformers
5.3.0, torch 2.14.1, CPU only) the rebuild reproduced both files byte for byte,
as well as `dev_manifest.csv` (SHA-256
`b2c938613293a40fb0b9b688c6f564a282a7dfe3c6f40f821cf9078995940501`) and
`full_study_manifest.csv` (SHA-256
`2c9bdef7cac13871d2e260785b33aa74f38dbdf4b6e86701532c2672ecf8cedb`). The check
exits with status 1 when a digest differs.

## Checking files before release

`python -m scripts.check_release_text <files>` reports any file that holds
eight or more consecutive words of a SciFact abstract or five or more of a
SciFact claim, and exits with status 1 when it finds one. Every file added in
this version passes. Run on the whole package it reports one file that was
released earlier, `results/supplement/citation_audit_20.csv`, where two audit
notes quote part of the claim they discuss.

## DOI

Archived on Zenodo under the concept DOI
<https://doi.org/10.5281/zenodo.24828280>, which always resolves to the latest
version. Version `V1.002` is <https://doi.org/10.5281/zenodo.24830029>; this
package is version `V1.003`.

## License

Released under the Creative Commons Attribution 4.0 International License
(CC BY 4.0); see `LICENSE` for the full legal code and
<https://creativecommons.org/licenses/by/4.0/> for a human-readable summary.
This matches the license recorded for the Zenodo archive.

Attribution: Wensheng Huang, *Provenance-Linked Evidence and Binding Veto:
Auditability Gains Without Detectable Grounded-Correctness Gains*, DOI
`10.5281/zenodo.24828280`. Please indicate whether changes were made.
