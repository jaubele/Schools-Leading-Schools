"""
Is a school's gap from its peers bigger than chance?

gap = actual rate - expected rate (mean of peers' rates), in proportion units internally.

Three ingredients of uncertainty:
  1. the school's own rate is a binomial proportion over n students  -> v_i
  2. the peers' average is built from noisy peer rates                -> v_exp
  3. real differences between "similar" schools that context does not
     explain (tau^2). Estimated from the data by method of moments:
         tau^2 = mean over schools of (gap^2 - v_i - v_exp) / (1 + 1/m),  floored at 0
     where m is the number of peers. A school is "unusual among peers" only if its gap
     exceeds this ordinary peer-to-peer variation, not merely sampling noise.

Two tests are reported:
  * sampling-only  (v_i + v_exp)                  -> "is the gap real, not a fluke?"
  * total          (v_i + v_exp + tau^2 (1+1/m))  -> "is it unusual even for peers?"
From these, each tested school gets a TIER (and a DIRECTION):
  * "exceptional"  - unusual even among peers (total test passes)
  * "clear gap"    - a real gap (sampling-only test passes) at least as large as the typical
                     peer-to-peer spread tau (times a chosen multiple), i.e. practically
                     meaningful, not just non-zero. NOT a rare event: about a third of schools
                     exceed 1 x tau, so use a higher multiple to shortlist outreach targets.
  * "within range" - anything else (including real but small gaps)
Both tests are corrected for testing hundreds of schools at once (Benjamini-Hochberg false
discovery rate), because at 5% some schools would be flagged purely by chance.

Assumptions worth knowing: rates are treated as independent binomials (ignores clustering
within districts); tau^2 is estimated on the same schools it is then applied to; the normal
approximation is rough for very small schools or rates near 0.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

FDR = 0.10


def sampling_var(rate_pct: pd.Series, n: pd.Series) -> pd.Series:
    """Binomial variance of a proportion (continuity-adjusted so a 0% rate has variance > 0)."""
    x = rate_pct / 100 * n
    p = (x + 0.5) / (n + 1)
    return p * (1 - p) / n


def expected_sampling_var(df: pd.DataFrame, peers: pd.DataFrame, min_peers: int = 5,
                          outcome: str = "chronic_absent_rate",
                          n_col: str = "eligible_enrollment") -> pd.DataFrame:
    """Variance of each school's expected rate, built from the SAME peers the expectation
    used (peers with an outcome that were not flagged as outliers). Returns v_exp and m."""
    ok = df[~df["flagged"] & df[outcome].notna()].set_index("cds")
    v = sampling_var(ok[outcome], ok[n_col])
    p = peers[peers["peer_cds"].isin(ok.index)].assign(v=lambda x: x["peer_cds"].map(v))
    agg = p.groupby("cds")["v"].agg(["sum", "count"])
    out = pd.DataFrame({"m": agg["count"], "v_exp": agg["sum"] / agg["count"] ** 2})
    return out[out["m"] >= min_peers]


def estimate_tau2(gap: pd.Series, v_i: pd.Series, v_exp: pd.Series, m: pd.Series) -> float:
    resid = (gap ** 2 - v_i - v_exp) / (1 + 1 / m)
    return float(max(0.0, resid.dropna().mean()))


def bh_fdr(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values (q-values). NaN p-values stay NaN."""
    q = pd.Series(np.nan, index=p.index)
    valid = p.dropna().sort_values()
    n = len(valid)
    adj = (valid * n / np.arange(1, n + 1))[::-1].cummin()[::-1].clip(upper=1.0)
    q.loc[adj.index] = adj
    return q


def test_gaps(gaps: pd.DataFrame, peers: pd.DataFrame, fdr: float = FDR, min_peers: int = 5,
              practical_mult: float = 1.0, outcome: str = "chronic_absent_rate",
              n_col: str = "eligible_enrollment"):
    """`gaps` needs cds, the outcome column (percent; default chronic_absent_rate), the
    denominator column n_col (default eligible_enrollment), expected (percent), flagged. A "clear gap" must be real AND at least `practical_mult` x tau in size (1.0 means
    one typical peer-to-peer spread, which roughly a third of schools exceed; raise it for a
    shorter, more selective list). Returns (results indexed like `gaps`, tau in points)."""
    d = gaps.copy()
    ev = expected_sampling_var(d, peers, min_peers, outcome, n_col)
    d = d.merge(ev, left_on="cds", right_index=True, how="left")
    d["v_i"] = sampling_var(d[outcome], d[n_col])
    d["gap_p"] = (d[outcome] - d["expected"]) / 100          # proportion units
    testable = d["v_exp"].notna() & d["gap_p"].notna() & ~d["flagged"]

    tau2 = estimate_tau2(d.loc[testable, "gap_p"], d.loc[testable, "v_i"],
                         d.loc[testable, "v_exp"], d.loc[testable, "m"])
    d["se_sampling"] = np.sqrt(d["v_i"] + d["v_exp"])
    d["se_total"] = np.sqrt(d["v_i"] + d["v_exp"] + tau2 * (1 + 1 / d["m"]))
    out = pd.DataFrame(index=d.index)
    out["gap_pp"] = d["gap_p"] * 100
    out["se_sampling_pp"] = d["se_sampling"] * 100
    out["se_total_pp"] = d["se_total"] * 100
    for tag in ["sampling", "total"]:
        z = d["gap_p"] / d[f"se_{tag}"]
        p = pd.Series(2 * norm.sf(z.abs()), index=d.index).where(testable)
        out[f"z_{tag}"] = z.where(testable)
        out[f"q_{tag}"] = bh_fdr(p)

    tau_pp = float(np.sqrt(tau2) * 100)
    tested = out["q_total"].notna()
    exceptional = out["q_total"].lt(fdr)
    clear = out["q_sampling"].lt(fdr) & out["gap_pp"].abs().ge(practical_mult * tau_pp)
    out["tier"] = np.where(~tested, "not tested",
                  np.where(exceptional, "exceptional",
                  np.where(clear, "clear gap", "within range")))
    out["direction"] = np.where(out["tier"].isin(["exceptional", "clear gap"]),
                                np.where(out["gap_pp"] < 0, "better than peers", "behind peers"),
                                "none")
    return out, tau_pp
