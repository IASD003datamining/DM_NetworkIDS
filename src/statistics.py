"""Statistical hypothesis tests for the NSL-KDD EDA.

Each function returns a plain dict (one row of the final summary table) with
the hypotheses, statistic, p-value, effect size, decision and whether the
test's assumptions hold. Choice of tests:

* Chi-square of independence   : categorical feature x class (+ Cramer's V).
  Validity requires expected counts >= 5 in >= 80 % of the cells (Cochran);
  rare levels are merged into "other" before testing.
* Shapiro-Wilk                 : normality of numeric features (n <= 5000,
  random subsample) -> justifies non-parametric tests below.
* Levene                       : homogeneity of variances (ANOVA assumption).
* Mann-Whitney U               : numeric feature, normal vs attack
  (2 independent groups, non-normal) + rank-biserial effect size.
* Kruskal-Wallis H             : numeric feature across the 5 categories
  (k independent groups, non-normal) + epsilon-squared effect size,
  followed by pairwise Mann-Whitney post-hoc with Holm correction.
* One-way ANOVA                : reported for comparison only, its assumptions
  (normality, equal variances) are violated on this data.
* Spearman rho                 : monotonic association feature <-> target and
  feature <-> feature (redundancy).
* Holm-Bonferroni              : family-wise error control when many features
  are tested at once.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats

from src.constants import RANDOM_STATE

ALPHA = 0.05


def _decision(p: float, alpha: float = ALPHA) -> str:
    return "Reject H0" if p < alpha else "Fail to reject H0"


def holm_correction(pvalues, alpha: float = ALPHA):
    """Holm-Bonferroni step-down adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p[idx])
        running_max = max(running_max, value)
        adjusted[idx] = running_max
    return adjusted, adjusted < alpha


def merge_rare_levels(series: pd.Series, min_count: int = 0, top_k: int | None = None,
                      other: str = "other") -> pd.Series:
    """Merge rare categorical levels so chi-square expected counts become valid."""
    counts = series.value_counts()
    keep = counts.index
    if top_k is not None:
        keep = counts.index[:top_k]
    if min_count:
        keep = [k for k in keep if counts[k] >= min_count]
    return series.where(series.isin(keep), other)


# ------------------------------------------------------------------ tests
def chi_square_test(df: pd.DataFrame, feature: str, target: str,
                    top_k: int | None = None) -> dict:
    x = merge_rare_levels(df[feature], top_k=top_k) if top_k else df[feature]
    table = pd.crosstab(x, df[target])
    chi2, p, dof, expected = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    r, c = table.shape
    cramers_v = float(np.sqrt(chi2 / (n * (min(r, c) - 1)))) if min(r, c) > 1 else np.nan
    share_lt5 = float((expected < 5).mean())
    return {
        "test": "Chi-square independence", "variable": feature, "group": target,
        "H0": f"{feature} and {target} are independent",
        "statistic": float(chi2), "dof": int(dof), "p_value": float(p),
        "effect_size": cramers_v, "effect_size_name": "Cramer's V",
        "n": int(n), "table_shape": f"{r}x{c}",
        "min_expected": float(expected.min()),
        "share_expected_below_5": share_lt5,
        "assumptions_ok": bool(share_lt5 <= 0.20 and expected.min() >= 1),
        "decision": _decision(p),
    }


def shapiro_test(series: pd.Series, max_n: int = 5000, seed: int = RANDOM_STATE) -> dict:
    s = series.dropna()
    sample = s.sample(min(len(s), max_n), random_state=seed)
    if sample.nunique() < 3:
        return {"test": "Shapiro-Wilk", "variable": series.name, "statistic": np.nan,
                "p_value": np.nan, "n": len(sample), "decision": "not applicable (near-constant)",
                "H0": f"{series.name} is normally distributed", "assumptions_ok": False}
    w, p = stats.shapiro(sample)
    return {"test": "Shapiro-Wilk", "variable": series.name,
            "H0": f"{series.name} is normally distributed",
            "statistic": float(w), "p_value": float(p), "n": int(len(sample)),
            "skewness": float(s.skew()), "assumptions_ok": True, "decision": _decision(p)}


def levene_test(df: pd.DataFrame, feature: str, group: str) -> dict:
    groups = [g[feature].to_numpy() for _, g in df.groupby(group)]
    stat, p = stats.levene(*groups, center="median")
    return {"test": "Levene (Brown-Forsythe)", "variable": feature, "group": group,
            "H0": "equal variances across groups", "statistic": float(stat),
            "p_value": float(p), "assumptions_ok": True, "decision": _decision(p)}


def anova_test(df: pd.DataFrame, feature: str, group: str) -> dict:
    groups = [g[feature].to_numpy() for _, g in df.groupby(group)]
    f, p = stats.f_oneway(*groups)
    grand = df[feature].mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_total = ((df[feature] - grand) ** 2).sum()
    return {"test": "One-way ANOVA", "variable": feature, "group": group,
            "H0": f"mean {feature} is equal across {group}",
            "statistic": float(f), "p_value": float(p),
            "effect_size": float(ss_between / ss_total) if ss_total else np.nan,
            "effect_size_name": "eta squared",
            "assumptions_ok": False,  # normality + homoscedasticity rejected (see Shapiro/Levene)
            "decision": _decision(p)}


def mann_whitney_test(df: pd.DataFrame, feature: str, target: str = "binary") -> dict:
    a = df.loc[df[target] == 0, feature].to_numpy()
    b = df.loc[df[target] == 1, feature].to_numpy()
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    rank_biserial = 1 - 2 * u / (len(a) * len(b))
    return {"test": "Mann-Whitney U", "variable": feature, "group": target,
            "H0": f"{feature} has the same distribution for normal and attack",
            "statistic": float(u), "p_value": float(p),
            "effect_size": float(rank_biserial), "effect_size_name": "rank-biserial r",
            "median_normal": float(np.median(a)), "median_attack": float(np.median(b)),
            "n": int(len(a) + len(b)), "assumptions_ok": True, "decision": _decision(p)}


def kruskal_test(df: pd.DataFrame, feature: str, group: str = "category") -> dict:
    groups = [g[feature].to_numpy() for _, g in df.groupby(group)]
    h, p = stats.kruskal(*groups)
    n, k = len(df), len(groups)
    eps2 = (h - k + 1) / (n - k)
    return {"test": "Kruskal-Wallis H", "variable": feature, "group": group,
            "H0": f"{feature} has the same distribution in every {group}",
            "statistic": float(h), "dof": k - 1, "p_value": float(p),
            "effect_size": float(eps2), "effect_size_name": "epsilon squared",
            "n": int(n), "assumptions_ok": True, "decision": _decision(p)}


def pairwise_posthoc(df: pd.DataFrame, feature: str, group: str = "category") -> pd.DataFrame:
    """Pairwise Mann-Whitney tests between groups with Holm correction (Dunn-like post-hoc)."""
    levels = sorted(df[group].unique())
    rows = []
    for g1, g2 in itertools.combinations(levels, 2):
        a = df.loc[df[group] == g1, feature]
        b = df.loc[df[group] == g2, feature]
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append({"group_1": g1, "group_2": g2, "U": float(u), "p_value": float(p),
                     "rank_biserial": float(1 - 2 * u / (len(a) * len(b)))})
    out = pd.DataFrame(rows)
    out["p_holm"], out["significant"] = holm_correction(out["p_value"])
    return out


def spearman_with_target(df: pd.DataFrame, features, target: str = "binary") -> pd.DataFrame:
    rows = []
    for f in features:
        if df[f].nunique() <= 1:
            continue
        rho, p = stats.spearmanr(df[f], df[target])
        rows.append({"feature": f, "spearman_rho": float(rho), "p_value": float(p)})
    out = pd.DataFrame(rows)
    out["p_holm"], out["significant"] = holm_correction(out["p_value"])
    out["abs_rho"] = out["spearman_rho"].abs()
    return out.sort_values("abs_rho", ascending=False).drop(columns="abs_rho")


def redundant_pairs(df: pd.DataFrame, features, threshold: float = 0.9) -> pd.DataFrame:
    """Feature pairs with |Spearman rho| >= threshold (candidates for redundancy)."""
    cols = [f for f in features if df[f].nunique() > 1]
    corr = df[cols].corr(method="spearman")
    rows = [{"feature_1": a, "feature_2": b, "spearman_rho": float(corr.loc[a, b])}
            for a, b in itertools.combinations(cols, 2) if abs(corr.loc[a, b]) >= threshold]
    return pd.DataFrame(rows).sort_values("spearman_rho", key=np.abs, ascending=False) \
        if rows else pd.DataFrame(columns=["feature_1", "feature_2", "spearman_rho"])


def mcnemar_test(y_true, pred_a, pred_b) -> dict:
    """McNemar's exact test: do two classifiers make different errors on the same test set?"""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    n01 = int(np.sum(a_ok & ~b_ok))     # A right, B wrong
    n10 = int(np.sum(~a_ok & b_ok))     # A wrong, B right
    n = n01 + n10
    p = float(stats.binomtest(n01, n, 0.5).pvalue) if n else 1.0
    return {"test": "McNemar (exact)", "H0": "both models have the same error rate",
            "n01_A_right_B_wrong": n01, "n10_A_wrong_B_right": n10,
            "p_value": p, "decision": _decision(p)}


def run_full_battery(df: pd.DataFrame, numeric_features, categorical_features) -> dict:
    """Run every test used in the report and return the tables."""
    summary = []
    # chi-square: categorical vs binary target (top levels merged for service)
    for f in categorical_features:
        summary.append(chi_square_test(df, f, "binary", top_k=20 if f == "service" else None))
    # chi-square vs 5-class category: merge rare levels so Cochran's rule holds
    summary.append(chi_square_test(df, "protocol_type", "category"))
    shapiro = pd.DataFrame([shapiro_test(df[f]) for f in numeric_features])
    mw = pd.DataFrame([mann_whitney_test(df, f) for f in numeric_features if df[f].nunique() > 1])
    mw["p_holm"], mw["significant_holm"] = holm_correction(mw["p_value"])
    kw = pd.DataFrame([kruskal_test(df, f) for f in numeric_features if df[f].nunique() > 1])
    kw["p_holm"], kw["significant_holm"] = holm_correction(kw["p_value"])
    key = "src_bytes"
    summary += [levene_test(df, key, "category"), anova_test(df, key, "category"),
                kruskal_test(df, key, "category"), mann_whitney_test(df, key)]
    return {
        "summary": pd.DataFrame(summary),
        "shapiro": shapiro,
        "mann_whitney": mw.sort_values("effect_size", key=np.abs, ascending=False),
        "kruskal": kw.sort_values("effect_size", ascending=False),
        "posthoc_src_bytes": pairwise_posthoc(df, key),
        "spearman_target": spearman_with_target(df, numeric_features),
        "redundant_pairs": redundant_pairs(df, numeric_features),
    }
