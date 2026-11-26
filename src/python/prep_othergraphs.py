"""
Miscellaneous figures used in the thesis text.

This module keeps manuscript-facing charts separate from the core data-prep
pipeline so they can be regenerated without rerunning the full workflow.
"""

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import PROJECT_ROOT, DERIVED_DIR
from prep_monthly_gdp import load_real_gdp
from prep_narrative_cmpi import load_targets


GDP_TARGETS = {
    2000: 7.0,
    2001: 7.0,
    2002: 7.0,
    2003: 7.0,
    2004: 7.0,
    2005: 8.0,
    2006: 8.0,
    2007: 8.0,
    2008: 8.0,
    2009: 8.0,
    2010: 8.0,
    2011: 8.0,
    2012: 7.5,
    2013: 7.5,
    2014: 7.5,
    2015: 7.0,
    2016: 6.75,
    2017: 6.5,
    2018: 6.5,
    2019: 6.25,
    2020: 6.0,
    2021: 6.0,
    2022: 5.5,
    2023: 5.0,
    2024: 5.0,
    2025: 5.0,
}


def build_quarterly_gdp_target_frame(start_year=2002, end_year=2025):
    """Return official quarterly real GDP growth alongside annual GWR targets."""
    gdp_df = load_real_gdp().copy()
    gdp_df["date"] = gdp_df["date"].dt.to_timestamp(how="end")
    gdp_df["year"] = gdp_df["date"].dt.year
    gdp_df["target_gdp"] = gdp_df["year"].map(GDP_TARGETS)

    mask = gdp_df["year"].between(start_year, end_year)
    return (
        gdp_df.loc[mask, ["date", "realgdpgrowth", "target_gdp"]]
        .dropna(subset=["realgdpgrowth", "target_gdp"])
        .sort_values("date")
        .reset_index(drop=True)
    )


def save_quarterly_gdp_vs_target_plot():
    """Save official quarterly real GDP growth against the annual GDP target."""
    plot_df = build_quarterly_gdp_target_frame()

    out_dir = PROJECT_ROOT / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.plot(
        plot_df["date"],
        plot_df["realgdpgrowth"],
        color="tab:blue",
        lw=1.8,
        label="Official quarterly real GDP growth",
    )
    ax.step(
        plot_df["date"],
        plot_df["target_gdp"],
        where="post",
        color="tab:orange",
        lw=1.8,
        label="Government GDP growth target",
    )
    ax.set_title("China: Official Real GDP Growth and Government Target")
    ax.set_ylabel("Year-on-year growth (%)")
    ax.set_xlabel("Date")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()

    out_path = out_dir / "quarterly_real_gdp_growth_vs_target.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved: {out_path}")


def build_monthly_cpi_target_frame(start_year=2002, end_year=2025):
    """Return monthly CPI inflation alongside the operative GWR CPI target."""
    cpi_df = pd.read_csv(DERIVED_DIR / "romer_china_data.csv", parse_dates=["date"])
    mask = cpi_df["date"].dt.year.between(start_year, end_year)
    return (
        cpi_df.loc[mask, ["date", "cpi", "target_cpi"]]
        .dropna(subset=["cpi", "target_cpi"])
        .sort_values("date")
        .reset_index(drop=True)
    )


def save_monthly_cpi_vs_target_plot():
    """Save monthly CPI inflation against the operative annual CPI target."""
    plot_df = build_monthly_cpi_target_frame()

    out_dir = PROJECT_ROOT / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.plot(
        plot_df["date"],
        plot_df["cpi"],
        color="tab:blue",
        lw=1.5,
        label="Monthly CPI inflation",
    )
    ax.step(
        plot_df["date"],
        plot_df["target_cpi"],
        where="post",
        color="tab:orange",
        lw=1.8,
        label="Government CPI target",
    )
    ax.axhline(0, color="0.35", lw=0.9, alpha=0.7)
    ax.set_title("China: CPI Inflation and Government Target")
    ax.set_ylabel("Year-on-year growth (%)")
    ax.set_xlabel("Date")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()

    out_path = out_dir / "monthly_cpi_vs_target.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved: {out_path}")


def build_monthly_hfi_policy_change_frame(start_year=2002, end_year=2025):
    """Return the monthly rate-change-only HFI shock series."""
    hfi_df = pd.read_csv(DERIVED_DIR / "hfi_core_data.csv", parse_dates=["date"])
    mask = hfi_df["date"].dt.year.between(start_year, end_year)
    return (
        hfi_df.loc[mask, ["date", "shock_policy_change"]]
        .dropna(subset=["shock_policy_change"])
        .sort_values("date")
        .reset_index(drop=True)
    )


def save_monthly_hfi_policy_change_shock_plot():
    """Save the monthly HFI shock series using rate-change dates only."""
    plot_df = build_monthly_hfi_policy_change_frame()

    out_dir = PROJECT_ROOT / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.plot(
        plot_df["date"],
        plot_df["shock_policy_change"],
        color="tab:red",
        lw=1.6,
        label="Rate-change-only HFI shock",
    )
    ax.axhline(0, color="0.35", lw=0.9, alpha=0.7)
    ax.set_title("China: Monthly HFI Policy-Change Shock Series")
    ax.set_ylabel("Monthly FR007 change")
    ax.set_xlabel("Date")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()

    out_path = out_dir / "monthly_hfi_policy_change_shock_series.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved: {out_path}")


def build_pre2015_fr007_policy_response_table():
    """Summarize monthly FR007 changes in months with pre-2015 policy adjustments."""
    panel_df = pd.read_csv(DERIVED_DIR / "cmpi_monthly_panel.csv", parse_dates=["date"])
    fr_df = pd.read_csv(DERIVED_DIR / "romer_china_data.csv", parse_dates=["date"])[["date", "FR007"]]

    sample = fr_df.merge(panel_df, on="date", how="left")
    sample = sample[sample["date"].between("2002-01-01", "2014-12-01")].copy()
    sample["dfr007"] = sample["FR007"].diff()

    policy_groups = {
        "RRR adjustments": ["存款准备金率RRR_RRRLarge"],
        "Benchmark rate adjustments": [
            "定期存款基准利率_TD1year",
            "中长期贷款基准利率_ML1_3years",
        ],
    }

    rows = []
    for label, cols in policy_groups.items():
        change = sample[cols].diff().sum(axis=1, min_count=1)
        event_mask = change.ne(0) & change.notna()
        tightening_mask = event_mask & change.gt(0)
        easing_mask = event_mask & change.lt(0)
        non_event_mask = ~event_mask
        rows.append(
            {
                "policy_action": label,
                "event_months": int(event_mask.sum()),
                "instrument_fr007_correlation": sample.loc[event_mask, [*cols, "dfr007"]]
                .assign(instrument_change=change[event_mask].values)[["instrument_change", "dfr007"]]
                .corr()
                .iloc[0, 1],
                "expected_sign_share": (
                    (sample.loc[tightening_mask, "dfr007"].gt(0).sum()
                    + sample.loc[easing_mask, "dfr007"].lt(0).sum())
                    / event_mask.sum()
                ),
                "non_event_months": int(non_event_mask.sum()),
                "non_event_mean_dfr007": sample.loc[non_event_mask, "dfr007"].mean(),
            }
        )

    table_df = pd.DataFrame(rows)
    out_path = DERIVED_DIR / "fr007_pre2015_policy_response_summary.csv"
    table_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")
    return table_df


def build_cmpi_vs_fr007_narrative_shock_frame(start_year=2002, end_year=2025):
    """Recreate FR007 and CMPI narrative residuals on a common monthly sample."""
    import numpy as np

    fr_df = pd.read_csv(DERIVED_DIR / "romer_china_data.csv", parse_dates=["date"]).copy()
    cmpi_df = pd.read_csv(DERIVED_DIR / "romer_china_data_cmpi.csv", parse_dates=["date"]).copy()

    base_cols = ["date", "cpi", "realgdp_monthly_yoy", "CNYUSDCPR", "CNYUSDSpot"]
    out = fr_df[base_cols + ["FR007"]].merge(cmpi_df[["date", "cmpi"]], on="date", how="inner")
    out = load_targets(out)
    out = out[out["date"].dt.year.between(start_year, end_year)].copy()
    out["cpi_gap"] = out["cpi"] - out["target_cpi"]
    out["gdp_gap"] = out["realgdp_monthly_yoy"] - out["target_gdp"]
    out["gap_pos"] = (out["gdp_gap"] - 1).clip(lower=0)
    out["gap_neg"] = out["gdp_gap"].clip(upper=1)
    out["fx_gap"] = np.where(
        out["date"].dt.year >= 2006,
        out["CNYUSDCPR"].diff() * (out["CNYUSDSpot"] - out["CNYUSDCPR"]),
        0,
    )
    for col in ["FR007", "cmpi", "cpi_gap", "gap_pos", "gap_neg", "fx_gap"]:
        out[f"{col}_l1"] = out[col].shift(1)

    fr_model_df = out.dropna(subset=["FR007", "FR007_l1", "cpi_gap_l1", "gap_pos_l1", "gap_neg_l1", "fx_gap_l1"]).copy()
    cmpi_model_df = out.dropna(subset=["cmpi", "cmpi_l1", "cpi_gap_l1", "gap_pos_l1", "gap_neg_l1", "fx_gap_l1"]).copy()

    def ols_residuals(df, y_col, x_cols):
        x = np.column_stack([np.ones(len(df)), df[x_cols].to_numpy()])
        y = df[y_col].to_numpy()
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        return y - x @ beta

    fr_model_df["fr007_narrative_shock"] = ols_residuals(
        fr_model_df,
        "FR007",
        ["FR007_l1", "cpi_gap_l1", "gap_pos_l1", "gap_neg_l1", "fx_gap_l1"],
    )
    cmpi_model_df["cmpi_narrative_shock"] = ols_residuals(
        cmpi_model_df,
        "cmpi",
        ["cmpi_l1", "cpi_gap_l1", "gap_pos_l1", "gap_neg_l1", "fx_gap_l1"],
    )

    return fr_model_df[["date", "fr007_narrative_shock"]].merge(
        cmpi_model_df[["date", "cmpi_narrative_shock"]],
        on="date",
        how="inner",
    )


def save_cmpi_vs_fr007_narrative_shock_plot():
    """Save a comparison chart of CMPI and FR007 narrative shock series."""
    plot_df = build_cmpi_vs_fr007_narrative_shock_frame()
    out_dir = PROJECT_ROOT / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.plot(plot_df["date"], plot_df["fr007_narrative_shock"], lw=1.5, label="FR007 narrative shock")
    ax.plot(plot_df["date"], plot_df["cmpi_narrative_shock"], lw=1.5, label="CMPI narrative shock")
    ax.axhline(0, color="0.35", lw=0.9, alpha=0.7)
    ax.set_title("Narrative Shock Series: FR007 vs CMPI")
    ax.set_ylabel("Policy-rule residual")
    ax.set_xlabel("Date")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()

    out_path = out_dir / "cmpi_vs_fr007_narrative_shock_series.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    save_quarterly_gdp_vs_target_plot()
    save_monthly_cpi_vs_target_plot()
    save_monthly_hfi_policy_change_shock_plot()
    build_pre2015_fr007_policy_response_table()
    save_cmpi_vs_fr007_narrative_shock_plot()


if __name__ == "__main__":
    main()
