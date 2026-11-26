"""
Tabulate same-day overlap between rate-change-only HFI policy events
and major Chinese macro releases recorded in the Wind economic calendar.

Output: Data/derived/hfi_policy_macro_overlap.csv
"""

import re

import pandas as pd

from config import RAW_DIR, DERIVED_DIR


CORE_RENAMES = {
    "逆回购利率": {"Unnamed: 1": "ReRepo7days"},
    "中期借贷便利MLF利率": {"Unnamed: 3": "MLF1year"},
    "贷款市场报价利率LPR": {"Unnamed: 1": "LPR1year"},
    "存款准备金率RRR": {"Unnamed: 1": "RRRLarge"},
    "定期存款基准利率": {"Unnamed: 2": "TD1year"},
    "中长期贷款基准利率": {"Unnamed: 1": "ML1-3years"},
}

CORE_LABELS = {
    "ReRepo7days": "7-day reverse repo",
    "MLF1year": "1-year MLF",
    "LPR1year": "1-year LPR",
    "RRRLarge": "RRR (large banks)",
    "TD1year": "1-year deposit benchmark",
    "ML1-3years": "1–3 year loan benchmark",
}

MAJOR_RELEASE_PATTERNS = {
    "CPI": "CPI",
    "PPI": "PPI",
    "工业增加值": "Industrial value added",
    "社会消费品零售总额": "Retail sales",
    "固定资产投资": "Fixed-asset investment",
    "GDP": "GDP",
}


def parse_policy_changes() -> pd.DataFrame:
    excel_file = pd.ExcelFile(RAW_DIR / "CMPI.xlsx")
    rows = []

    for sheet_name in excel_file.sheet_names:
        clean_name = re.sub(r"[（）()]", "", sheet_name).strip()
        if clean_name not in CORE_RENAMES:
            continue

        df = pd.read_excel(RAW_DIR / "CMPI.xlsx", sheet_name=sheet_name)
        df = df.iloc[1:].copy()
        df.rename(columns={df.columns[0]: "date"}, inplace=True)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df[df["date"].dt.year >= 2000]
        df.rename(columns=CORE_RENAMES[clean_name], inplace=True)

        for col in CORE_RENAMES[clean_name].values():
            vals = df[["date", col]].dropna().sort_values("date").copy()
            vals["_prev"] = vals[col].shift(1)
            changed = vals[vals["_prev"].notna() & (vals[col] != vals["_prev"])][["date"]]
            changed["policy_event"] = CORE_LABELS[col]
            rows.append(changed)

    policy = pd.concat(rows, ignore_index=True)
    return (
        policy.groupby("date")["policy_event"]
        .agg(lambda s: "; ".join(dict.fromkeys(s)))
        .reset_index()
    )


def parse_major_macro_releases() -> tuple[pd.DataFrame, pd.Timestamp]:
    rows = []
    for path in sorted((RAW_DIR / "经济日历").glob("*.xlsx")):
        try:
            df = pd.read_excel(path)
        except Exception:
            continue
        required = {"日期", "国家/地区", "指标名称"}
        if not required.issubset(df.columns):
            continue

        china = df[df["国家/地区"].eq("中国")].copy()
        china["date"] = pd.to_datetime(china["日期"], errors="coerce")
        rows.append(china[["date", "指标名称"]])

    macro = pd.concat(rows, ignore_index=True).dropna(subset=["date"])
    first_usable_date = macro["date"].min()

    pattern = "|".join(MAJOR_RELEASE_PATTERNS)
    major = macro[macro["指标名称"].astype(str).str.contains(pattern, regex=True)].copy()

    def classify(label: str) -> str:
        for raw, clean in MAJOR_RELEASE_PATTERNS.items():
            if raw in str(label):
                return clean
        raise ValueError(f"Unclassified macro release: {label}")

    major["macro_release"] = major["指标名称"].map(classify)
    major = (
        major.groupby("date")["macro_release"]
        .agg(lambda s: "; ".join(dict.fromkeys(s)))
        .reset_index()
    )
    return major, first_usable_date


def main() -> pd.DataFrame:
    policy = parse_policy_changes()
    macro, first_usable_date = parse_major_macro_releases()

    overlap = policy.merge(macro, on="date", how="inner").sort_values("date")
    overlap.to_csv(DERIVED_DIR / "hfi_policy_macro_overlap.csv", index=False)

    covered_policy_dates = policy[policy["date"] >= first_usable_date]
    print(f"Calendar coverage begins: {first_usable_date.date()}")
    print(f"Covered rate-change dates: {len(covered_policy_dates)}")
    print(f"Overlap dates: {len(overlap)}")
    print(f"Overlap share: {len(overlap) / len(covered_policy_dates):.1%}")
    print(f"Saved: {DERIVED_DIR / 'hfi_policy_macro_overlap.csv'}")
    return overlap


if __name__ == "__main__":
    main()
