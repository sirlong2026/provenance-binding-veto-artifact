"""Exact power analysis for the exact two-sided McNemar test used in the paper.

No model calls, no changes to frozen artifacts. Power is computed by exact
enumeration over the number of discordant pairs and the direction split, so the
result is deterministic and reproducible without SciPy.

Usage:  python scripts/power_mcnemar_exact.py
Writes: results/supplement/power_simulation.json
        results/supplement/power_simulation.csv
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "supplement"

ALPHAS = {"unadjusted_0.05": 0.05, "bonferroni_3_0.0167": 0.05 / 3}
LOG2 = math.log(2.0)
MAX_N = 600

_threshold_cache: dict[tuple[int, str], int] = {}


def reject_threshold(d: int, alpha_name: str) -> int:
    """Largest k with 2 * sum_{i<=k} C(d,i)/2^d <= alpha; -1 when none exists."""
    key = (d, alpha_name)
    if key in _threshold_cache:
        return _threshold_cache[key]
    alpha = ALPHAS[alpha_name]
    if d == 0:
        _threshold_cache[key] = -1
        return -1
    total = 0.0
    log_term = -d * LOG2
    result = -1
    for i in range(0, d // 2 + 1):
        if i > 0:
            log_term += math.log(d - i + 1) - math.log(i)
        total += math.exp(log_term)
        if 2.0 * total <= alpha:
            result = i
        elif result >= 0:
            break
    _threshold_cache[key] = result
    return result


def binom_pmf(n: int, k: int, p: float) -> float:
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    log_value = (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )
    return math.exp(log_value)


def tail_low(d: int, k: int, q: float) -> float:
    """P(X <= k) for X ~ Binomial(d, q), by log-space recurrence."""
    if k < 0:
        return 0.0
    if k >= d:
        return 1.0
    if q <= 0.0:
        return 1.0
    if q >= 1.0:
        return 0.0
    log_q = math.log(q)
    log_1mq = math.log1p(-q)
    log_term = d * log_1mq
    total = math.exp(log_term)
    for j in range(0, k):
        log_term += math.log(d - j) - math.log(j + 1) + log_q - log_1mq
        total += math.exp(log_term)
    return min(1.0, total)


def tail_high(d: int, k: int, q: float) -> float:
    """P(X >= k) for X ~ Binomial(d, q)."""
    if k <= 0:
        return 1.0
    if k > d:
        return 0.0
    return max(0.0, 1.0 - tail_low(d, k - 1, q))


def exact_power(n: int, p10: float, p01: float, alpha_name: str) -> float:
    """Power of the exact two-sided McNemar test at N paired claims."""
    r = p10 + p01
    if r <= 0.0:
        return 0.0
    if r > 1.0:
        raise ValueError("discordant rate above 1")
    q = p10 / r
    total = 0.0
    for d in range(1, n + 1):
        pd = binom_pmf(n, d, r)
        if pd == 0.0:
            continue
        k = reject_threshold(d, alpha_name)
        if k < 0:
            continue
        total += pd * (tail_low(d, k, q) + tail_high(d, d - k, q))
    return min(1.0, total)


def min_detectable_delta(n: int, r: float, alpha_name: str, target: float = 0.80,
                         iterations: int = 18) -> float | None:
    """Smallest net difference, all discordance in one direction, reaching target power."""
    lo, hi = 0.0, r
    if exact_power(n, hi, 0.0, alpha_name) < target:
        return None
    for _ in range(iterations):
        mid = (lo + hi) / 2
        if exact_power(n, mid, 0.0, alpha_name) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def required_n(p10: float, p01: float, alpha_name: str, target: float = 0.80,
               lo: int = 20, hi: int = MAX_N, step: int = 10) -> int | None:
    """Smallest N (multiple of step) reaching target power, by monotone linear scan."""
    n = lo
    while n <= hi:
        if exact_power(n, p10, p01, alpha_name) >= target:
            return n
        n += step
    return None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    observed = {
        "VT3_vs_VT2_as_observed": {"p10": 1 / 60, "p01": 2 / 60},
        "PL_veto_vs_PL_advisory_as_observed": {"p10": 0 / 60, "p01": 6 / 60},
        "NL_veto_vs_NL_advisory_as_observed": {"p10": 1 / 60, "p01": 6 / 60},
        "post_hoc_PL_advisory_vs_VT3_as_observed": {"p10": 8 / 60, "p01": 0 / 60},
        "post_hoc_NL_advisory_vs_VT3_as_observed": {"p10": 7 / 60, "p01": 0 / 60},
    }

    for name, rates in observed.items():
        for alpha_name in ALPHAS:
            rows.append(
                {
                    "scenario": name,
                    "N": 60,
                    "alpha_name": alpha_name,
                    "alpha": round(ALPHAS[alpha_name], 6),
                    "p10": round(rates["p10"], 6),
                    "p01": round(rates["p01"], 6),
                    "net_delta": round(rates["p10"] - rates["p01"], 6),
                    "discordant_rate": round(rates["p10"] + rates["p01"], 6),
                    "power": round(exact_power(60, rates["p10"], rates["p01"], alpha_name), 6),
                    "required_N_for_80pct_power": required_n(rates["p10"], rates["p01"], alpha_name),
                }
            )
            print("done", name, alpha_name, flush=True)

    for n in (60, 120, 180, 300):
        for r in (0.10, 0.15, 0.20):
            for delta in (0.05, 0.10, 0.1167, 0.1333, 0.15, 0.20):
                if delta > r:
                    continue
                p10 = (r + delta) / 2
                p01 = (r - delta) / 2
                for alpha_name in ALPHAS:
                    rows.append(
                        {
                            "scenario": "grid",
                            "N": n,
                            "alpha_name": alpha_name,
                            "alpha": round(ALPHAS[alpha_name], 6),
                            "p10": round(p10, 6),
                            "p01": round(p01, 6),
                            "net_delta": round(delta, 6),
                            "discordant_rate": round(r, 6),
                            "power": round(exact_power(n, p10, p01, alpha_name), 6),
                            "required_N_for_80pct_power": "",
                        }
                    )
        print("grid done for N =", n, flush=True)

    mde = {}
    for n in (60, 120):
        for alpha_name in ALPHAS:
            for r in (0.10, 0.15, 0.20):
                mde[f"N{n}_r{r}_{alpha_name}"] = min_detectable_delta(n, r, alpha_name)
        print("mde done for N =", n, flush=True)

    summary = {
        "method": "exact enumeration of discordant-pair counts and direction split for the "
                  "two-sided exact McNemar test; deterministic, no Monte Carlo noise",
        "alphas": ALPHAS,
        "observed_scenarios": observed,
        "min_detectable_net_delta_for_80pct_power": {
            k: (None if v is None else round(v, 6)) for k, v in mde.items()
        },
        "notes": [
            "Observed scenarios use the discordant-pair rates actually observed in the frozen scores.",
            "A single reverse discordant pair changes the PL veto p-value from 0.03125 to 0.125.",
            "Grid rows split discordance symmetrically around the net difference.",
            f"required_N_for_80pct_power is searched up to N={MAX_N} in steps of 10; None means not reached.",
            "Minimum detectable deltas are reported for N=60 and N=120 only.",
        ],
    }

    (OUT / "power_simulation.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with (OUT / "power_simulation.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("rows:", len(rows))
    print("\nobserved scenarios at N=60:")
    for row in rows:
        if row["scenario"] != "grid":
            print(
                f"  {row['scenario']:44s} {row['alpha_name']:20s} "
                f"delta={row['net_delta']:+.4f} power={row['power']:.4f} "
                f"required_N_80pct={row['required_N_for_80pct_power']}"
            )
    print("\nminimum detectable net delta for 80% power:")
    for k, v in sorted(mde.items()):
        print(f"  {k:36s} {'not reached' if v is None else format(v, '.4f')}")


if __name__ == "__main__":
    main()
