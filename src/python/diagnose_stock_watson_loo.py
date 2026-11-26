"""
Leave-One-Out diagnostic for Stock-Watson monthly GDP distribution.

For each indicator in DEFAULT_INDICATOR_COLS, re-runs the Stock-Watson
distribution with that indicator removed and compares the resulting monthly
real GDP path to the full-information (all-four-indicator) baseline.

Outputs (under data/derived/):
    - gdp_loo_indicator_series.csv   wide panel of baseline + LOO series
    - gdp_loo_indicator_summary.csv  descriptive deviation metrics
    - gdp_loo_indicator_tests.csv    statistical tests of LOO vs baseline

Outputs (under outputs/diagnostics/):
    - gdp_loo_levels.png             overlaid level series
    - gdp_loo_yoy_diff.png           per-indicator YoY differences over time

Requires `data/derived/gdp_monthly_df.csv` produced by `prep_monthly_gdp.py`.
"""

from __future__ import annotations

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from config import PROJECT_ROOT, DERIVED_DIR
from stock_watson_distribute import DEFAULT_INDICATOR_COLS, prepare_and_run


INPUT_CSV = DERIVED_DIR / "gdp_monthly_df.csv"
OUT_DIAG_DIR = PROJECT_ROOT / "outputs" / "diagnostics"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_input() -> pd.DataFrame:
    if not INPUT_CSV.exists():
        sys.exit(
            f"Missing input file: {INPUT_CSV}\n"
            "Run `python src/python/prep_monthly_gdp.py` first."
        )
    df = pd.read_csv(INPUT_CSV)
    df["date"] = pd.to_datetime(df["date"])
    needed = ["date", "realgdp", *DEFAULT_INDICATOR_COLS]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        sys.exit(f"Input is missing required columns: {missing}")
    return df[needed].copy()


def _run(df: pd.DataFrame, indicator_cols: list[str]) -> pd.Series:
    """Run Stock-Watson on the full sample and return the monthly GDP series."""
    out = prepare_and_run(df, break_year=None, indicator_cols=indicator_cols)
    s = out.set_index("date")["realgdp_monthly"].dropna()
    s.name = None
    return s


def _yoy(s: pd.Series) -> pd.Series:
    return s.pct_change(12) * 100


def _theils_u(loo_yoy: pd.Series, base_yoy: pd.Series) -> float:
    """RMSE(loo - base) / RMSE(no-change forecast of base)."""
    diff = (loo_yoy - base_yoy).dropna()
    naive = base_yoy.diff().dropna()
    num = float(np.sqrt((diff ** 2).mean()))
    den = float(np.sqrt((naive ** 2).mean()))
    if den == 0 or not np.isfinite(den):
        return np.nan
    return num / den


def _ljung_box(x: np.ndarray, lags: list[int]) -> dict[int, tuple[float, float]]:
    """Ljung-Box Q statistic and p-value at each lag."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    x = x - x.mean()
    denom = float((x * x).sum())
    out = {}
    if denom == 0 or n < max(lags) + 5:
        return {h: (np.nan, np.nan) for h in lags}
    acf = []
    for k in range(1, max(lags) + 1):
        acf.append(float((x[k:] * x[:-k]).sum()) / denom)
    acf = np.asarray(acf)
    for h in lags:
        ks = np.arange(1, h + 1)
        q = n * (n + 2) * float(((acf[:h] ** 2) / (n - ks)).sum())
        p = 1.0 - stats.chi2.cdf(q, df=h)
        out[h] = (q, p)
    return out


def _diebold_mariano(d: np.ndarray, lags: int = 12) -> tuple[float, float]:
    """
    Diebold-Mariano test on a loss-differential series d_t.
    Returns (DM stat, two-sided p-value) using Newey-West HAC variance.
    """
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < lags + 5:
        return (np.nan, np.nan)
    d_bar = d.mean()
    dd = d - d_bar
    gamma0 = float((dd * dd).mean())
    var = gamma0
    for k in range(1, lags + 1):
        gamma_k = float((dd[k:] * dd[:-k]).mean())
        w = 1.0 - k / (lags + 1.0)
        var += 2.0 * w * gamma_k
    if var <= 0:
        return (np.nan, np.nan)
    dm_stat = d_bar / np.sqrt(var / n)
    p_value = 2.0 * (1.0 - stats.norm.cdf(abs(dm_stat)))
    return (float(dm_stat), float(p_value))


# ---------------------------------------------------------------------------
# Metrics & tests
# ---------------------------------------------------------------------------

def _descriptive_row(indicator: str, base: pd.Series, loo: pd.Series,
                      quarterly_gdp: pd.Series) -> dict:
    aligned = pd.concat({"base": base, "loo": loo}, axis=1).dropna()
    base_a, loo_a = aligned["base"], aligned["loo"]
    diff = loo_a - base_a

    base_yoy = _yoy(base_a).dropna()
    loo_yoy = _yoy(loo_a).dropna()
    yoy = pd.concat({"base": base_yoy, "loo": loo_yoy}, axis=1).dropna()
    yoy_diff = yoy["loo"] - yoy["base"]

    pearson = float(yoy["loo"].corr(yoy["base"], method="pearson"))
    spearman = float(yoy["loo"].corr(yoy["base"], method="spearman"))

    base_dir = np.sign(base_a.diff()).dropna()
    loo_dir = np.sign(loo_a.diff()).dropna()
    dir_join = pd.concat({"b": base_dir, "l": loo_dir}, axis=1).dropna()
    dir_match = float((dir_join["b"] == dir_join["l"]).mean())

    theil = _theils_u(yoy["loo"], yoy["base"])

    return {
        "dropped_indicator": indicator,
        "n_months": int(len(aligned)),
        "level_max_abs_diff": float(diff.abs().max()),
        "level_mean_abs_diff": float(diff.abs().mean()),
        "level_rmse": float(np.sqrt((diff ** 2).mean())),
        "yoy_max_abs_diff_pp": float(yoy_diff.abs().max()),
        "yoy_mean_abs_diff_pp": float(yoy_diff.abs().mean()),
        "yoy_pearson_corr": pearson,
        "yoy_spearman_corr": spearman,
        "yoy_theils_u": theil,
        "mom_direction_match_share": dir_match,
    }


def _tests_row(indicator: str, base: pd.Series, loo: pd.Series) -> dict:
    aligned = pd.concat({"base": base, "loo": loo}, axis=1).dropna()
    base_a, loo_a = aligned["base"], aligned["loo"]
    diff = (loo_a - base_a).values

    base_yoy = _yoy(base_a).dropna()
    loo_yoy = _yoy(loo_a).dropna()
    yoy = pd.concat({"base": base_yoy, "loo": loo_yoy}, axis=1).dropna()
    base_y = yoy["base"].values
    loo_y = yoy["loo"].values
    yoy_diff = loo_y - base_y

    # Paired t-test on YoY differences
    if np.allclose(yoy_diff, 0):
        t_stat, t_p = (0.0, 1.0)
    else:
        t_res = stats.ttest_rel(loo_y, base_y)
        t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)

    # Wilcoxon signed-rank
    try:
        if np.allclose(yoy_diff, 0):
            w_stat, w_p = (0.0, 1.0)
        else:
            w_res = stats.wilcoxon(loo_y, base_y, zero_method="wilcox")
            w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
    except ValueError:
        w_stat, w_p = (np.nan, np.nan)

    # Levene variance equality
    lev_res = stats.levene(loo_y, base_y, center="median")
    lev_stat, lev_p = float(lev_res.statistic), float(lev_res.pvalue)

    # KS two-sample on YoY distributions
    ks_res = stats.ks_2samp(loo_y, base_y)
    ks_stat, ks_p = float(ks_res.statistic), float(ks_res.pvalue)

    # Ljung-Box on the level-difference series
    if np.allclose(diff, 0) or len(diff) < 24:
        lb6_stat = lb6_p = lb12_stat = lb12_p = np.nan
    else:
        lb = _ljung_box(diff, lags=[6, 12])
        lb6_stat, lb6_p = lb[6]
        lb12_stat, lb12_p = lb[12]

    # Diebold-Mariano on squared YoY differences vs zero (loss differential
    # = squared difference between LOO YoY and baseline YoY; H0: zero mean)
    dm_stat, dm_p = _diebold_mariano(yoy_diff ** 2 - 0.0, lags=12)

    return {
        "dropped_indicator": indicator,
        "paired_t_stat": t_stat, "paired_t_pvalue": t_p,
        "wilcoxon_stat": w_stat, "wilcoxon_pvalue": w_p,
        "levene_stat": lev_stat, "levene_pvalue": lev_p,
        "ks_stat": ks_stat, "ks_pvalue": ks_p,
        "ljungbox6_stat": lb6_stat, "ljungbox6_pvalue": lb6_p,
        "ljungbox12_stat": lb12_stat, "ljungbox12_pvalue": lb12_p,
        "dm_stat": dm_stat, "dm_pvalue": dm_p,
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _plot_levels(panel: pd.DataFrame, out_path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(panel.index, panel["realgdp_monthly_baseline"],
            color="black", lw=1.8, label="Baseline (all indicators)")
    cmap = plt.get_cmap("tab10")
    loo_cols = [c for c in panel.columns if c.startswith("loo_")]
    for i, col in enumerate(loo_cols):
        ax.plot(panel.index, panel[col],
                color=cmap(i), lw=1.0, alpha=0.85,
                label=f"Drop: {col[len('loo_'):]}")
    ax.set_title("Stock-Watson Monthly GDP: Leave-One-Out Indicator Comparison")
    ax.set_ylabel("Monthly real GDP (亿元)")
    ax.set_xlabel("Date")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.9, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_yoy_diff(panel: pd.DataFrame, indicators: list[str], out_path) -> None:
    base_yoy = _yoy(panel["realgdp_monthly_baseline"])
    fig, axes = plt.subplots(len(indicators), 1, figsize=(11, 2.5 * len(indicators)),
                              sharex=True)
    if len(indicators) == 1:
        axes = [axes]
    for ax, ind in zip(axes, indicators):
        loo_yoy = _yoy(panel[f"loo_{ind}"])
        ax.plot(panel.index, loo_yoy - base_yoy, color="tab:blue", lw=1.2)
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_ylabel(f"Drop:\n{ind}\n(pp)", fontsize=9)
        ax.grid(alpha=0.25)
    axes[0].set_title("YoY Growth Difference: LOO − Baseline (percentage points)")
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("  Stock-Watson Leave-One-Out indicator diagnostic")
    print("=" * 60)

    df = _load_input()
    indicators = list(DEFAULT_INDICATOR_COLS)

    print("\n[1/2] Baseline (all four indicators)")
    base = _run(df, indicators)

    loo_series: dict[str, pd.Series] = {}
    for i, ind in enumerate(indicators, start=1):
        print(f"\n[2/2] LOO {i}/{len(indicators)}: dropping '{ind}'")
        others = [c for c in indicators if c != ind]
        loo_series[ind] = _run(df, others)

    # Wide panel
    panel = pd.DataFrame({"realgdp_monthly_baseline": base})
    for ind, s in loo_series.items():
        panel[f"loo_{ind}"] = s
        panel[f"diff_{ind}"] = s - base
    panel = panel.sort_index()
    panel.index.name = "date"

    quarterly_gdp = df.dropna(subset=["realgdp"]).set_index("date")["realgdp"]

    summary_rows = [_descriptive_row(ind, base, loo_series[ind], quarterly_gdp)
                    for ind in indicators]
    summary = pd.DataFrame(summary_rows)

    test_rows = [_tests_row(ind, base, loo_series[ind]) for ind in indicators]
    tests = pd.DataFrame(test_rows)

    # Save outputs
    OUT_DIAG_DIR.mkdir(parents=True, exist_ok=True)
    series_path = DERIVED_DIR / "gdp_loo_indicator_series.csv"
    summary_path = DERIVED_DIR / "gdp_loo_indicator_summary.csv"
    tests_path = DERIVED_DIR / "gdp_loo_indicator_tests.csv"
    levels_png = OUT_DIAG_DIR / "gdp_loo_levels.png"
    yoy_png = OUT_DIAG_DIR / "gdp_loo_yoy_diff.png"

    panel.reset_index().to_csv(series_path, index=False)
    summary.to_csv(summary_path, index=False)
    tests.to_csv(tests_path, index=False)

    _plot_levels(panel, levels_png)
    _plot_yoy_diff(panel, indicators, yoy_png)

    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    print("\nDescriptive summary:")
    print(summary.to_string(index=False))
    print("\nStatistical tests:")
    print(tests.to_string(index=False))

    print("\nSaved files:")
    for p in [series_path, summary_path, tests_path, levels_png, yoy_png]:
        print(f"  {p}")


if __name__ == "__main__":
    main()
