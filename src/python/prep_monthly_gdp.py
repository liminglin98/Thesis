"""
Monthly GDP estimation using Stock & Watson (2010) distribution method.
Cells 0–40 of the original Data_Monthly notebook.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gc
from itertools import combinations
from math import factorial
from functools import reduce
from config import PROJECT_ROOT, RAW_DIR, DERIVED_DIR
from fetch_akshare import fetch_urban_fai
from stock_watson_distribute import DEFAULT_INDICATOR_COLS, prepare_and_run


# ---------------------------------------------------------------------------
# Individual data loaders
# ---------------------------------------------------------------------------

def load_consumption():
    df = pd.read_csv(
        RAW_DIR / "Social Consumption Retail Sales.csv",
        encoding="gbk", sep=",", header=2, index_col=0, engine="python",
    )
    df = df.iloc[:2, :].copy().T.rename_axis("date").reset_index()
    df["date"] = pd.to_datetime(df["date"], format="%Y年%m月", errors="coerce")
    df.columns = ["date", "current consumption", "cumulative consumption"]

    year = df["date"].dt.year
    month = df["date"].dt.month
    feb_cum = df.loc[month.eq(2)].set_index(year[month.eq(2)])["cumulative consumption"]
    for m in [1, 2]:
        mask = month.eq(m) & df["current consumption"].isna()
        df.loc[mask, "current consumption"] = year[mask].map(feb_cum) / 2
    return df


def load_trade():
    df = pd.read_csv(
        RAW_DIR / "Export-Import.csv",
        encoding="gbk", sep=",", header=2, index_col=0, engine="python",
    )
    df = df.iloc[[12], :].copy().T.rename_axis("date").reset_index()
    df["date"] = pd.to_datetime(df["date"], format="%Y年%m月", errors="coerce")
    df.columns = ["date", "trade balance"]

    spot_df = pd.read_excel(RAW_DIR / "CNYUSD_Spot_Rate.xlsx")
    spot_df = spot_df[["指标名称", "CFETS:即期汇率:美元兑人民币"]].rename(
        columns={"指标名称": "date", "CFETS:即期汇率:美元兑人民币": "CNYUSDSpot"}
    )
    spot_df = spot_df.iloc[4:-2]
    spot_df["date"] = pd.to_datetime(spot_df["date"])
    spot_df = spot_df[spot_df["date"].dt.year >= 2000]
    spot_df["CNYUSDSpot"] = pd.to_numeric(spot_df["CNYUSDSpot"], errors="coerce")
    spot_df = spot_df.groupby(spot_df["date"].dt.to_period("M"))["CNYUSDSpot"].mean().reset_index()
    spot_df["date"] = spot_df["date"].dt.to_timestamp()

    df = df.merge(spot_df[["date", "CNYUSDSpot"]], on="date", how="left")
    # Raw trade balance is USD thousands. Convert to RMB yi (100 million RMB).
    df["trade balance"] = (
        pd.to_numeric(df["trade balance"], errors="coerce")
        * df["CNYUSDSpot"] / 100_000
    )
    df = df.drop(columns=["CNYUSDSpot"])
    return df, spot_df


def load_fai():
    fai_df = pd.read_csv(
        RAW_DIR / "Fixed Asset Investment.csv",
        encoding="gbk", sep=",", header=2, index_col=0, engine="python",
    )
    fai_df = fai_df.iloc[[0], :].copy().T.rename_axis("date").reset_index()
    fai_df["date"] = pd.to_datetime(fai_df["date"], format="%Y年%m月", errors="coerce")
    fai_df.columns = ["date", "fai growth"]

    urbanfai_df = fetch_urban_fai()
    if "月份" not in urbanfai_df.columns:
        urbanfai_df["月份"] = pd.to_datetime(urbanfai_df["月份"], format="%Y年%m月份", errors="coerce")
    else:
        urbanfai_df["月份"] = pd.to_datetime(urbanfai_df["月份"], errors="coerce")

    years = sorted(
        y for y in urbanfai_df["月份"].dt.year.dropna().astype(int).unique() if y >= 2000
    )
    jan_dates = pd.to_datetime([f"{y}-01-01" for y in years])
    missing_jan = jan_dates[~jan_dates.isin(urbanfai_df["月份"].values)]
    if len(missing_jan) > 0:
        urbanfai_df = pd.concat([urbanfai_df, pd.DataFrame({"月份": missing_jan})], ignore_index=True)
        urbanfai_df = urbanfai_df.sort_values("月份").reset_index(drop=True)

    urbanfai_df = urbanfai_df[["月份", "当月", "自年初累计"]].rename(
        columns={"月份": "date", "当月": "current", "自年初累计": "cumulative"}
    )
    year = urbanfai_df["date"].dt.year
    month = urbanfai_df["date"].dt.month
    feb_cum = urbanfai_df.loc[month.eq(2)].set_index(year[month.eq(2)])["cumulative"]
    for m in [1, 2]:
        mask = month.eq(m) & urbanfai_df["current"].isna()
        urbanfai_df.loc[mask, "current"] = year[mask].map(feb_cum) / 2

    # Merge and backcast
    _fai = fai_df[["date", "fai growth"]].copy()
    _fai["date"] = pd.to_datetime(_fai["date"], errors="coerce")
    _urb = urbanfai_df[["date", "current", "cumulative"]].copy()
    _urb["date"] = pd.to_datetime(_urb["date"], errors="coerce")
    _urb["cumulative"] = pd.to_numeric(_urb["cumulative"], errors="coerce")
    _urb["current"] = pd.to_numeric(_urb["current"], errors="coerce")

    proxyfai_df = _fai.merge(_urb, on="date", how="outer").sort_values("date").set_index("date")
    proxyfai_df["fai growth"] = pd.to_numeric(proxyfai_df["fai growth"], errors="coerce")

    # Find anchor year
    valid_mask = (
        proxyfai_df["cumulative"].notna()
        & (proxyfai_df["cumulative"] > 0)
        & (proxyfai_df.index.year >= 2008)
    )
    anchor_year = int(proxyfai_df.index[valid_mask].year.min())

    # Backcast cumulative
    for yr in range(anchor_year - 1, 1999, -1):
        for mo in range(2, 13):
            date_curr = pd.Timestamp(year=yr, month=mo, day=1)
            date_next = pd.Timestamp(year=yr + 1, month=mo, day=1)
            if date_curr not in proxyfai_df.index or date_next not in proxyfai_df.index:
                continue
            cum_next = proxyfai_df.loc[date_next, "cumulative"]
            growth_next = proxyfai_df.loc[date_next, "fai growth"]
            if pd.notna(cum_next) and cum_next > 0 and pd.notna(growth_next):
                proxyfai_df.loc[date_curr, "cumulative"] = cum_next / (1 + growth_next / 100)

    # Derive current from cumulative
    for yr in proxyfai_df.index.year.unique():
        for mo in range(1, 13):
            date = pd.Timestamp(year=int(yr), month=mo, day=1)
            if date not in proxyfai_df.index:
                continue
            if mo == 2:
                feb_cum_val = proxyfai_df.loc[date, "cumulative"]
                if pd.notna(feb_cum_val):
                    proxyfai_df.loc[date, "current"] = feb_cum_val / 2
                    jan = pd.Timestamp(year=int(yr), month=1, day=1)
                    if jan in proxyfai_df.index:
                        proxyfai_df.loc[jan, "current"] = feb_cum_val / 2
            elif mo > 2:
                if pd.isna(proxyfai_df.loc[date, "current"]):
                    prev = pd.Timestamp(year=int(yr), month=mo - 1, day=1)
                    if prev in proxyfai_df.index:
                        cum_this = proxyfai_df.loc[date, "cumulative"]
                        cum_prev = proxyfai_df.loc[prev, "cumulative"]
                        if pd.notna(cum_this) and pd.notna(cum_prev):
                            proxyfai_df.loc[date, "current"] = cum_this - cum_prev

    proxyfai_df.columns = ["fai_growth", "proxy_fai", "proxy_cumulative_fai"]
    return proxyfai_df


def load_government():
    gov_df = pd.read_csv(
        RAW_DIR / "NationalGovSpend.csv",
        encoding="gbk", sep=",", header=2, index_col=0, engine="python",
    )
    gov_df = gov_df.iloc[[0], :].copy().T.rename_axis("date").reset_index()
    gov_df["date"] = pd.to_datetime(gov_df["date"], format="%Y年%m月", errors="coerce")
    gov_df.columns = ["date", "gov_spend_ytd"]
    gov_df = gov_df.sort_values("date").reset_index(drop=True)
    gov_df["gov_spend_ytd"] = pd.to_numeric(gov_df["gov_spend_ytd"], errors="coerce")

    year = gov_df["date"].dt.year
    month = gov_df["date"].dt.month
    feb_cum = gov_df.loc[month.eq(2)].set_index(year[month.eq(2)])["gov_spend_ytd"]

    gov_df["gov_spend_current"] = np.nan
    for m in [1, 2]:
        mask = month.eq(m)
        gov_df.loc[mask, "gov_spend_current"] = year[mask].map(feb_cum) / 2

    ytd_by_date = gov_df.set_index("date")["gov_spend_ytd"]
    mar_plus = month.gt(2)
    prev_dates = gov_df.loc[mar_plus, "date"] - pd.DateOffset(months=1)
    gov_df.loc[mar_plus, "gov_spend_current"] = (
        gov_df.loc[mar_plus, "gov_spend_ytd"].values - prev_dates.map(ytd_by_date).values
    )

    # Fill Dec 2000-2009 from annual totals
    annualgov_df = pd.read_csv(
        RAW_DIR / "AnnualGovSpend.csv",
        encoding="gbk", sep=",", header=2, index_col=0, engine="python",
    )
    annualgov_df = annualgov_df.iloc[[0], :].copy().T.rename_axis("date").reset_index()
    annualgov_df["date"] = pd.to_datetime(annualgov_df["date"], format="%Y年", errors="coerce")
    annualgov_df.columns = ["date", "gov_spend_annual"]
    annualgov_df["gov_spend_annual"] = pd.to_numeric(annualgov_df["gov_spend_annual"], errors="coerce")
    annual_by_year = annualgov_df.set_index(annualgov_df["date"].dt.year)["gov_spend_annual"]

    ytd_by_date = gov_df.set_index("date")["gov_spend_ytd"]
    dec_mask = (gov_df["date"].dt.month == 12) & (gov_df["date"].dt.year.between(2000, 2009))
    for i in gov_df.index[dec_mask]:
        yr = gov_df.loc[i, "date"].year
        annual = annual_by_year.get(yr, np.nan)
        nov_date = pd.Timestamp(year=yr, month=11, day=1)
        nov_ytd = ytd_by_date.get(nov_date, np.nan)
        if pd.notna(annual):
            gov_df.loc[i, "gov_spend_ytd"] = annual
            gov_df.loc[i, "gov_spend_current"] = annual - nov_ytd if pd.notna(nov_ytd) else np.nan

    return gov_df


def load_cpi():
    frames = []
    for fname in ["cpi2015.csv", "cpi2016-2020.csv", "cpi2021-2025.csv"]:
        df = pd.read_csv(
            RAW_DIR / fname,
            encoding="gbk", sep=",", header=2, index_col=0, engine="python",
        )
        df = df.iloc[[0], :].copy().T.rename_axis("date").reset_index()
        df["date"] = pd.to_datetime(df["date"], format="%Y年%m月", errors="coerce")
        df.columns = ["date", "cpi"]
        df["cpi"] = df["cpi"] - 100
        frames.append(df)

    cpi_df = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset="date")
        .sort_values("date")
        .reset_index(drop=True)
    )
    return cpi_df


def load_real_gdp():
    gdp_df = pd.read_excel(RAW_DIR / "China_RealGDP.xlsx")
    gdp_df = gdp_df[["指标名称", "中国:GDP:不变价:当季值", "中国:GDP:不变价:当季同比"]].rename(
        columns={"指标名称": "date", "中国:GDP:不变价:当季值": "realgdp", "中国:GDP:不变价:当季同比": "realgdpgrowth"}
    )
    gdp_df = gdp_df.iloc[4:-2]
    gdp_df["date"] = pd.to_datetime(gdp_df["date"]).dt.to_period("Q")
    gdp_df = gdp_df[gdp_df["date"].dt.year >= 2000]
    gdp_df["realgdp"] = pd.to_numeric(gdp_df["realgdp"], errors="coerce")
    gdp_df["realgdpgrowth"] = pd.to_numeric(gdp_df["realgdpgrowth"], errors="coerce")

    # Backcast
    gdp_df = gdp_df.sort_values("date").set_index("date")
    for q in sorted(gdp_df.index, reverse=True):
        if pd.isna(gdp_df.loc[q, "realgdp"]):
            q_plus4 = q + 4
            if q_plus4 in gdp_df.index:
                gdp_next = gdp_df.loc[q_plus4, "realgdp"]
                growth_next = gdp_df.loc[q_plus4, "realgdpgrowth"]
                if pd.notna(gdp_next) and pd.notna(growth_next):
                    gdp_df.loc[q, "realgdp"] = gdp_next / (1 + growth_next / 100)
    gdp_df = gdp_df.reset_index()

    # Build chained GDP
    gdp_df = gdp_df.sort_values("date").reset_index(drop=True)
    anchor_idx = gdp_df["realgdp"].last_valid_index()
    chain_gdp = gdp_df["realgdp"].copy()
    for i in range(anchor_idx - 4, -1, -1):
        growth_forward = gdp_df.loc[i + 4, "realgdpgrowth"]
        level_forward = chain_gdp.iloc[i + 4]
        if pd.notna(growth_forward) and pd.notna(level_forward):
            chain_gdp.iloc[i] = level_forward / (1 + growth_forward / 100)
    gdp_df["realgdp_chained"] = chain_gdp
    return gdp_df


def load_neer():
    neer_df = pd.read_csv(
        RAW_DIR / "RBCNBIS_PC1.csv", encoding="gbk", sep=",", header=0, index_col=0, engine="python"
    )
    neer_df = neer_df.reset_index().rename(columns={"observation_date": "date", "RBCNBIS_PC1": "neer_yoy"})
    neer_df["date"] = pd.to_datetime(neer_df["date"], errors="coerce")
    return neer_df


# ---------------------------------------------------------------------------
# Combine and run Stock-Watson
# ---------------------------------------------------------------------------

def combine_monthly(cpi_df, gov_df, proxyfai_df, trade_df, consump_df, spot_df, neer_df, gdp_df):
    gdp_monthly_df = reduce(
        lambda left, right: pd.merge(left, right, on="date", how="outer"),
        [
            cpi_df[["date", "cpi"]],
            gov_df[["date", "gov_spend_current"]],
            proxyfai_df[["proxy_fai"]].reset_index(),
            trade_df[["date", "trade balance"]],
            consump_df[["date", "current consumption"]],
            spot_df[["date", "CNYUSDSpot"]],
            neer_df[["date", "neer_yoy"]],
        ]
    ).sort_values("date").reset_index(drop=True)

    # Map quarterly GDP
    gdp_q = gdp_df[["date", "realgdp_chained"]].copy()
    gdp_q["date"] = gdp_q["date"].dt.to_timestamp(how="end").dt.to_period("M").dt.to_timestamp()
    gdp_monthly_df = gdp_monthly_df.merge(
        gdp_q.rename(columns={"realgdp_chained": "realgdp"}), on="date", how="left"
    )

    # Keep official quarterly YoY growth at quarter-end months for diagnostics.
    gdp_yoy_q = gdp_df[["date", "realgdpgrowth"]].copy()
    gdp_yoy_q["date"] = gdp_yoy_q["date"].dt.to_timestamp(how="end").dt.to_period("M").dt.to_timestamp()
    gdp_monthly_df = gdp_monthly_df.merge(
        gdp_yoy_q.rename(columns={"realgdpgrowth": "realgdpgrowth_quarterly"}), on="date", how="left"
    )

    gdp_monthly_df = gdp_monthly_df[gdp_monthly_df["date"] < "2026-01-01"].reset_index(drop=True)
    return gdp_monthly_df


def save_gdp_construction_plot(gdp_monthly_df):
    """Save proxy monthly GDP YoY with reported quarterly GDP YoY points."""
    out_dir = PROJECT_ROOT / "outputs" / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    monthly = gdp_monthly_df[["date", "realgdp_monthly_yoy"]].dropna().copy()
    quarterly = gdp_monthly_df[["date", "realgdpgrowth_quarterly"]].dropna().copy()

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.plot(
        monthly["date"],
        monthly["realgdp_monthly_yoy"],
        color="tab:blue",
        lw=1.6,
        label="Proxy monthly GDP YoY",
    )
    ax.scatter(
        quarterly["date"],
        quarterly["realgdpgrowth_quarterly"],
        color="tab:red",
        s=22,
        zorder=3,
        label="Reported quarterly GDP YoY (quarter-end)",
    )
    ax.set_title("Monthly GDP Construction: YoY Growth Rate")
    ax.set_ylabel("YoY growth (%)")
    ax.set_xlabel("Date")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.9)
    fig.tight_layout()

    out_path = out_dir / "gdp_quarterly_vs_proxy_monthly.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved: {out_path}")


def _iter_indicator_subsets(indicator_cols):
    for size in range(len(indicator_cols) + 1):
        yield from combinations(indicator_cols, size)


def _subset_key(subset):
    subset = set(subset)
    return tuple(col for col in DEFAULT_INDICATOR_COLS if col in subset)


def _quarterly_adding_up_max_abs_diff(result):
    monthly = (
        result[["date", "realgdp", "realgdp_monthly"]]
        .dropna(subset=["realgdp_monthly"])
        .copy()
    )
    quarter = monthly["date"].dt.to_period("Q")
    quarterly_sum = monthly.groupby(quarter)["realgdp_monthly"].sum()
    quarterly_gdp = monthly.loc[monthly["realgdp"].notna(), ["date", "realgdp"]].copy()
    quarterly_gdp.index = quarterly_gdp["date"].dt.to_period("Q")
    return float((quarterly_sum - quarterly_gdp["realgdp"]).abs().max())


def _save_shapley_contribution_svg(summary, out_path):
    plot_df = summary.sort_values("share_pct", ascending=False).reset_index(drop=True)
    width, height = 760, 360
    left, right, top, bottom = 185, 40, 60, 52
    chart_width = width - left - right
    bar_height = 34
    gap = 22
    max_share = max(100.0, float(plot_df["share_pct"].max()))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="28" text-anchor="middle" font-family="Arial, sans-serif" font-size="18" fill="#111827">Monthly GDP indicator contribution to within-quarter allocation</text>',
    ]

    for tick in range(0, 101, 20):
        x = left + chart_width * tick / max_share
        parts.append(
            f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{height - bottom}" stroke="#d1d5db" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{height - bottom + 22}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="#4b5563">{tick}</text>'
        )

    for i, row in plot_df.iterrows():
        y = top + i * (bar_height + gap)
        bar_width = chart_width * float(row["share_pct"]) / max_share
        parts.append(
            f'<text x="{left - 12}" y="{y + bar_height / 2 + 5:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="14" fill="#111827">{row["component"]}</text>'
        )
        parts.append(
            f'<rect x="{left}" y="{y}" width="{bar_width:.1f}" height="{bar_height}" rx="4" fill="#2563eb" fill-opacity="0.85"/>'
        )
        parts.append(
            f'<text x="{left + bar_width + 8:.1f}" y="{y + bar_height / 2 + 5:.1f}" font-family="Arial, sans-serif" font-size="13" fill="#111827">{row["share_pct"]:.1f}%</text>'
        )

    parts.append(
        f'<text x="{left + chart_width / 2:.1f}" y="{height - 10}" text-anchor="middle" font-family="Arial, sans-serif" font-size="13" fill="#374151">Shapley contribution share (%)</text>'
    )
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def run_gdp_indicator_contribution_diagnostic(gdp_monthly_df):
    """
    Quantify each monthly indicator block's contribution to the inferred
    within-quarter monthly GDP path using a Shapley decomposition.
    """
    gdp_monthly_df = gdp_monthly_df.copy()
    gdp_monthly_df["date"] = pd.to_datetime(gdp_monthly_df["date"])

    component_labels = {
        "current consumption": "Consumption",
        "proxy_fai": "Investment / FAI",
        "gov_spend_current": "Government spending",
        "trade balance": "Net exports",
    }
    indicator_cols = DEFAULT_INDICATOR_COLS.copy()

    subset_paths = {}
    subset_add_up_diffs = {}
    for subset in _iter_indicator_subsets(indicator_cols):
        key = _subset_key(subset)
        print(f"\nRunning monthly-GDP subset diagnostic: {key or ('no indicators',)}")
        result = prepare_and_run(
            gdp_monthly_df,
            break_year=None,
            indicator_cols=list(key),
        )
        path = result.set_index("date")["realgdp_monthly"].dropna()
        subset_paths[key] = path
        subset_add_up_diffs[key] = _quarterly_adding_up_max_abs_diff(result)
        del result
        gc.collect()

    empty_key = ()
    full_key = _subset_key(indicator_cols)
    common_index = subset_paths[full_key].index
    empty_path = subset_paths[empty_key].reindex(common_index)

    # Scalar characteristic function: how far each subset moves the monthly
    # allocation away from the no-indicator benchmark.
    values = {}
    for key, path in subset_paths.items():
        aligned = path.reindex(common_index)
        values[key] = float((aligned - empty_path).abs().sum())

    n = len(indicator_cols)
    shapley_rows = []
    for indicator in indicator_cols:
        contribution = 0.0
        others = [col for col in indicator_cols if col != indicator]
        for subset in _iter_indicator_subsets(others):
            subset_key = _subset_key(subset)
            with_indicator_key = _subset_key((*subset, indicator))
            weight = (
                factorial(len(subset))
                * factorial(n - len(subset) - 1)
                / factorial(n)
            )
            contribution += weight * (
                values[with_indicator_key] - values[subset_key]
            )
        shapley_rows.append(
            {
                "component": component_labels[indicator],
                "indicator_column": indicator,
                "absolute_contribution": contribution,
            }
        )

    summary = pd.DataFrame(shapley_rows)
    total_deviation = values[full_key]
    summary["share_pct"] = np.where(
        total_deviation != 0,
        100 * summary["absolute_contribution"] / total_deviation,
        np.nan,
    )
    summary = summary.sort_values("absolute_contribution", ascending=False).reset_index(drop=True)

    # Accounting checks.
    baseline = subset_paths[full_key].reindex(common_index)
    current_baseline = gdp_monthly_df.set_index("date")["realgdp_monthly"].dropna().reindex(common_index)
    baseline_max_abs_diff = float((baseline - current_baseline).abs().max())
    shapley_sum_diff = float(summary["absolute_contribution"].sum() - total_deviation)
    add_up_max_abs_diff = max(subset_add_up_diffs.values())

    diagnostics = pd.DataFrame(
        [
            {"check": "subset_count", "value": len(subset_paths)},
            {"check": "full_model_total_absolute_deviation", "value": total_deviation},
            {"check": "shapley_sum_minus_total_deviation", "value": shapley_sum_diff},
            {"check": "full_subset_vs_current_baseline_max_abs_diff", "value": baseline_max_abs_diff},
            {"check": "quarterly_adding_up_max_abs_diff", "value": add_up_max_abs_diff},
        ]
    )

    out_dir = PROJECT_ROOT / "outputs" / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = DERIVED_DIR / "gdp_indicator_shapley_contributions.csv"
    diagnostics_path = DERIVED_DIR / "gdp_indicator_shapley_diagnostics.csv"
    summary.to_csv(summary_path, index=False)
    diagnostics.to_csv(diagnostics_path, index=False)

    figure_path = out_dir / "gdp_indicator_shapley_contributions.svg"
    _save_shapley_contribution_svg(summary, figure_path)

    print(f"Saved: {summary_path}")
    print(f"Saved: {diagnostics_path}")
    print(f"Saved: {figure_path}")
    return summary, diagnostics


def main():
    print("=" * 60)
    print("  prep_monthly_gdp: Building monthly GDP dataset")
    print("=" * 60)

    consump_df = load_consumption()
    trade_df, spot_df = load_trade()
    proxyfai_df = load_fai()
    gov_df = load_government()
    cpi_df = load_cpi()
    gdp_df = load_real_gdp()
    neer_df = load_neer()

    gdp_monthly_df = combine_monthly(cpi_df, gov_df, proxyfai_df, trade_df, consump_df, spot_df, neer_df, gdp_df)
    gdp_monthly_df = prepare_and_run(gdp_monthly_df, break_year=None)

    # Save intermediate result for downstream scripts
    gdp_monthly_df.to_csv(DERIVED_DIR / "gdp_monthly_df.csv", index=False)
    print(f"Saved: {DERIVED_DIR / 'gdp_monthly_df.csv'}")

    # Save appendix figure used in slides
    save_gdp_construction_plot(gdp_monthly_df)
    run_gdp_indicator_contribution_diagnostic(gdp_monthly_df)
    return gdp_monthly_df


if __name__ == "__main__":
    main()
