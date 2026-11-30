"""Static (matplotlib/seaborn) figures for the notebooks and the PDF report.

Every function returns the Figure and optionally saves it, so notebooks stay
short and the report figures are regenerated identically by anyone.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.constants import CATEGORY_ORDER

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {"Normal": "#4C72B0", "DoS": "#DD8452", "Probe": "#55A868", "R2L": "#C44E52", "U2R": "#8172B3"}


def _save(fig, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def plot_class_distribution(df, path=None):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    counts = df["category"].value_counts().reindex(CATEGORY_ORDER)
    axes[0].bar(counts.index, counts.values, color=[PALETTE[c] for c in counts.index])
    axes[0].set_yscale("log")
    axes[0].set_title("Records per attack category (log scale)")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v, f"{v:,}\n({100 * v / counts.sum():.2f}%)", ha="center", va="bottom", fontsize=8)
    top = df.loc[df.label != "normal", "label"].value_counts()
    axes[1].barh(top.index[::-1], top.values[::-1], color="#DD8452")
    axes[1].set_xscale("log")
    axes[1].set_title("Records per attack type (log scale)")
    axes[1].tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    return _save(fig, path)


def plot_numeric_distributions(df, columns, path=None, log=True, hue="binary"):
    n = len(columns)
    ncols = 3
    fig, axes = plt.subplots(int(np.ceil(n / ncols)), ncols, figsize=(5 * ncols, 3.4 * np.ceil(n / ncols)))
    for ax, col in zip(np.ravel(axes), columns):
        data = df[[col, hue]].copy()
        if log:
            data[col] = np.log1p(data[col].clip(lower=0))
        sns.histplot(data=data, x=col, hue=hue, bins=50, stat="density", common_norm=False,
                     element="step", ax=ax)
        ax.set_title(f"{'log1p(' + col + ')' if log else col}")
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    fig.tight_layout()
    return _save(fig, path)


def plot_boxplots_by_class(df, columns, path=None):
    n = len(columns)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4.2))
    for ax, col in zip(np.atleast_1d(axes), columns):
        data = df[[col, "category"]].copy()
        data[col] = np.log1p(data[col].clip(lower=0))
        sns.boxplot(data=data, x="category", y=col, order=CATEGORY_ORDER, hue="category",
                    palette=PALETTE, legend=False, ax=ax, fliersize=1)
        ax.set_ylabel(f"log1p({col})")
        ax.set_xlabel("")
    fig.tight_layout()
    return _save(fig, path)


def plot_categorical(df, column, path=None, top=15):
    top_levels = df[column].value_counts().head(top).index
    sub = df[df[column].isin(top_levels)]
    ct = pd.crosstab(sub[column], sub["category"]).reindex(columns=CATEGORY_ORDER, fill_value=0)
    ct = ct.loc[top_levels]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ct.plot(kind="bar", stacked=True, ax=ax, color=[PALETTE[c] for c in ct.columns], width=.8)
    ax.set_title(f"{column}: top {len(top_levels)} values by attack category")
    ax.set_ylabel("records")
    fig.tight_layout()
    return _save(fig, path)


def plot_correlation_heatmap(corr: pd.DataFrame, path=None, title="Spearman correlation"):
    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True,
                linewidths=.2, cbar_kws={"shrink": .6}, ax=ax)
    ax.set_title(title)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    return _save(fig, path)


def plot_target_correlation(spearman_df, path=None, top=20):
    d = spearman_df.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(d["feature"], d["spearman_rho"],
            color=["#C44E52" if v > 0 else "#4C72B0" for v in d["spearman_rho"]])
    ax.axvline(0, color="k", lw=.8)
    ax.set_title("Spearman correlation with attack (binary target)")
    ax.set_xlabel("rho")
    fig.tight_layout()
    return _save(fig, path)


def plot_skew_log(skew_df, path=None):
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(skew_df))
    ax.bar(x - .2, skew_df["skew_raw"], .4, label="raw")
    ax.bar(x + .2, skew_df["skew_log1p"], .4, label="log1p")
    ax.set_xticks(x, skew_df["feature"], rotation=45, ha="right")
    ax.set_yscale("symlog")
    ax.set_title("Skewness before / after log1p transform")
    ax.legend()
    fig.tight_layout()
    return _save(fig, path)


def plot_validation_curve(cv_results: pd.DataFrame, param: str, path=None, group=None,
                          title=None, logx=False):
    """Mean CV macro-F1 (+/- std) vs one hyper-parameter, optionally one line per `group`."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    pcol = f"param_{param}"
    df = cv_results.copy()
    df[pcol] = df[pcol].astype(str).replace({"nan": "None"})
    groups = [(None, df)] if group is None else df.groupby(df[f"param_{group}"].astype(str))
    for g, d in groups:
        agg = d.groupby(pcol).agg(m=("mean_test_f1_macro", "max"), s=("std_test_f1_macro", "mean"),
                                  t=("mean_train_f1_macro", "max"))
        try:
            agg.index = agg.index.astype(float)
            agg = agg.sort_index()
        except ValueError:
            pass
        xs = agg.index.astype(str) if agg.index.dtype == object else agg.index
        lab = f"{group.replace('model__', '')}={g}" if g is not None else "validation"
        ax.errorbar(xs, agg["m"], yerr=agg["s"], marker="o", capsize=3, label=lab)
        if group is None:
            ax.plot(xs, agg["t"], "--", marker=".", label="train")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(param.replace("model__", ""))
    ax.set_ylabel("CV macro-F1")
    ax.set_title(title or f"Validation curve: {param}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def plot_importance(imp_df, value_col, path=None, top=20, title="Feature importance"):
    d = imp_df.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 7))
    err = d["importance_std"] if "importance_std" in d else None
    ax.barh(d["feature"], d[value_col], xerr=err, color="#4C72B0")
    ax.set_title(title)
    fig.tight_layout()
    return _save(fig, path)
