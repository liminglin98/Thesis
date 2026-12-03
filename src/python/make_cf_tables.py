"""Build the counterfactual summary tables (Typst) from the Counterfactual.jl CSV outputs.

Reads  outputs/main_results/a4_diagnostics/{2022,2025}/a4_{policy_effects,effect_bands,shock_size}_s*.csv
       outputs/robustness/irf_seg_2015_2022/a4_{policy_effects,effect_bands}_s2022.csv (if present)
Writes outputs/main_results/tables/cf_summary_s2022.typ   (main text)
       outputs/main_results/tables/cf_summary_s2025.typ   (appendix)
       outputs/main_results/tables/cf_robustness_s2022.typ (appendix)
       outputs/main_results/tables/cf_penalty.typ (robustness section)

All effects are policy-induced (counterfactual minus BVAR baseline), averaged over 2023-01..2025-12.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
A4 = ROOT / "outputs" / "main_results" / "a4_diagnostics"
SEG = ROOT / "outputs" / "robustness" / "irf_seg_2015_2022"
WIDE = ROOT / "outputs" / "robustness" / "covid_wide" / "main_results" / "a4_diagnostics" / "2022"
OUT = ROOT / "outputs" / "main_results" / "tables"

RULES = [
    ("CPI + GDP + REER", "Full"),
    ("CPI + GDP Targeting", "CPI + GDP"),
    ("CPI Targeting", "CPI only"),
]
RULE_NOTE = " Rules: *Full* = CPI + GDP + REER; *CPI + GDP*; *CPI only* (@sec:loss)."
SPECS = [("unrestricted", "Main"), ("signrestr", "Ease-only"), ("cpitrunc", "No puzzle")]


def load(path, key=("rule", "spec")):
    with open(path) as f:
        return {tuple(r[k] for k in key): r for r in csv.DictReader(f)}


def num(x, nd=2, sign=True):
    v = float(x)
    if v != v:  # NaN
        return "–"
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    s = s.replace("-", "−")
    return "0.00" if s in ("+0.00", "−0.00") else s


def load_sample(d, s):
    eff = load(d / f"a4_policy_effects_s{s}.csv")
    bands = load(d / f"a4_effect_bands_s{s}.csv")
    size_p = d / f"a4_shock_size_s{s}.csv"
    size = load(size_p) if size_p.exists() else {}
    return eff, bands, size


def max_sigma(z):
    if not z:
        return "–"
    return num(max(float(z["narr_maxabs_over_sd"]), float(z["hfi_maxabs_over_sd"])), 1, sign=False)


def band_cells(b):
    if not b:
        return ["–", "–", "–"]
    return [num(b["d_cpi_p50"]), f"#box[\\[{num(b['d_cpi_p16'])}, {num(b['d_cpi_p84'])}\\]]",
            num(b["prob_close_half_gap"], 2, sign=False)]


def summary_table(s, label, caption_extra=""):
    eff, bands, size = load_sample(A4 / s, s)
    gap = float(next(iter(bands.values()))["cpi_gap"])
    rows = []
    for rule, rlab in RULES:
        first = True
        for spec, slab in SPECS:
            e, b, z = eff[(rule, spec)], bands.get((rule, spec)), size.get((rule, spec))
            rcell = f"table.cell(rowspan: {len(SPECS)})[{rlab}]" if first else None
            first = False
            cells = [slab, num(e["d_cpi"]), *band_cells(b), num(e["d_fr007"]), num(e["d_gdp"]), max_sigma(z)]
            rows.append(([rcell] if rcell else []) + [f"[{c}]" for c in cells])
    body = ",\n    ".join(", ".join(r) for r in rows)
    sample_txt = "2002–2022" if s == "2022" else "2002–2025"
    return f"""#{{
  set text(size: 8pt)
  set par(justify: false)
  [#figure(
  table(
    columns: (7.2em, 8.8em, auto, auto, 8.2em, auto, auto, auto, auto),
    align: (left, left, right, right, center, right, right, right, right),
    column-gutter: 0em,
    stroke: none,
    table.hline(),
    table.header(
      [*Rule*], [*Spec*], [*$Delta$CPI*], [*Median*], [*68% band*], [*$P_(1\\/2)$*],
      [*$Delta$FR007*], [*$Delta$GDP*], [*$max |tilde(nu)| \\/ sigma$*],
    ),
    table.hline(stroke: 0.5pt),
    {body},
    table.hline(),
  ),
  caption: [Policy-induced effects, 2023–2025 averages (pp), BVAR and IRFs estimated on {sample_txt}. $Delta$ is the counterfactual minus the BVAR baseline. $Delta$CPI, $Delta$FR007 and $Delta$GDP are from the point-estimate solve, with one narrative and one HFI shock dated January 2023; the median and 68% band re-solve the counterfactual for each of the paired IRF posterior draws. The CPI gap (GWR target minus baseline CPI) is {gap:.2f}pp; $P_(1\\/2)$ is the posterior probability that $Delta$CPI closes at least half of it. *Main*: unrestricted solve. *Ease-only*: policy-induced FR007 deviation $<= 0$ in months with baseline CPI below target. *No puzzle*: leading positive horizons of the CPI IRFs set to zero. Last column: largest recovered shock relative to the standard deviation of that identified shock (@sec:loss).{RULE_NOTE}{caption_extra}],
)<{label}>]
}}
"""


def robustness_table():
    eff, bands, size = load_sample(A4 / "2022", "2022")
    variants = [
        ("lambda_nu_1.0", "Penalty"),
        ("narr_only", "Narr. only"),
        ("hfi_only", "HFI only"),
    ]
    rows = []
    for rule, rlab in RULES:
        for spec, vlab in variants:
            e, b, z = eff[(rule, spec)], bands.get((rule, spec)), size.get((rule, spec))
            rows.append([rlab, vlab, num(e["d_cpi"]), *band_cells(b), num(e["d_fr007"]), num(e["d_gdp"]), max_sigma(z)])
    # lambda_pi = 2 (full mandate with doubled inflation weight)
    rule = "More CPI Focused"
    e, b, z = eff[(rule, "unrestricted")], bands.get((rule, "unrestricted")), size.get((rule, "unrestricted"))
    rows.append(["Full", "$lambda_pi = 2$", num(e["d_cpi"]), *band_cells(b),
                 num(e["d_fr007"]), num(e["d_gdp"]), max_sigma(z)])
    # post-2015 IRFs
    if (SEG / "a4_policy_effects_s2022.csv").exists():
        seff, sbands, ssize = load_sample(SEG, "2022")
        for rule, rlab in RULES:
            e, b, z = seff[(rule, "unrestricted")], sbands.get((rule, "unrestricted")), ssize.get((rule, "unrestricted"))
            rows.append([rlab, "#box[2015–22 IRFs]", num(e["d_cpi"]), *band_cells(b),
                         num(e["d_fr007"]), num(e["d_gdp"]), max_sigma(z)])
    # wider COVID window (Jan 2020 - Jun 2021) in both the baseline BVAR and the IRF VARs
    wide_gap = ""
    if (WIDE / "a4_policy_effects_s2022.csv").exists():
        weff, wbands, wsize = load_sample(WIDE, "2022")
        wide_gap = f"{float(next(iter(wbands.values()))['cpi_gap']):.2f}"
        for rule, rlab in RULES:
            for spec, vlab in [("unrestricted", "Wide"), ("cpitrunc", "#box[Wide, no puzzle]")]:
                e, b, z = weff[(rule, spec)], wbands.get((rule, spec)), wsize.get((rule, spec))
                rows.append([rlab, vlab, num(e["d_cpi"]), *band_cells(b),
                             num(e["d_fr007"]), num(e["d_gdp"]), max_sigma(z)])
    body = ",\n    ".join(", ".join(f"[{c}]" for c in r) for r in rows)
    return f"""#{{
  set text(size: 8pt)
  set par(justify: false)
  show figure: set block(breakable: true)
  [#figure(
  table(
    columns: (7.2em, 8.8em, auto, auto, 8.2em, auto, auto, auto, auto),
    align: (left, left, right, right, center, right, right, right, right),
    column-gutter: 0em,
    stroke: none,
    table.hline(),
    table.header(
      [*Rule*], [*Variant*], [*$Delta$CPI*], [*Median*], [*68% band*], [*$P_(1\\/2)$*],
      [*$Delta$FR007*], [*$Delta$GDP*], [*$max |tilde(nu)| \\/ sigma$*],
    ),
    table.hline(stroke: 0.5pt),
    {body},
    table.hline(),
  ),
  caption: [Robustness of the policy-induced effects, 2023–2025 averages (pp), 2002–2022 BVAR baseline. Columns as in @tab:cf-summary; posterior bands are reported only where computed. *Penalty*: adds the shock-size penalty with $lambda_nu = 1$. *Narr. only* / *HFI only*: a single identification scheme. *2015–22 IRFs*: narrative and HFI IRFs re-estimated on 2015–2022, with the baseline unchanged. *Wide*: one COVID dummy per month from January 2020 to June 2021 in both the baseline BVAR and the IRF VARs. This changes the baseline itself, so the CPI gap becomes {wide_gap}pp.{RULE_NOTE}],
)<tab:cf-robustness>]
}}
"""


def penalty_table():
    """Main solve against the shock-size-penalty variants, both estimation samples."""
    variants = [("unrestricted", "0 (main)"), ("lambda_nu_0.1", "0.1"), ("lambda_nu_1.0", "1")]
    rows = []
    for s, slab in (("2022", "2002–2022"), ("2025", "2002–2025")):
        eff, bands, size = load_sample(A4 / s, s)
        rows.append(f"table.cell(colspan: 8)[_Sample {slab}_]")
        for rule, rlab in RULES:
            for spec, lam in variants:
                e, b, z = eff[(rule, spec)], bands.get((rule, spec)), size.get((rule, spec))
                cells = [rlab, lam, num(e["d_cpi"]), *band_cells(b), num(e["d_fr007"]), max_sigma(z)]
                rows.append(", ".join(f"[{c}]" for c in cells))
    body = ",\n    ".join(rows)
    return f"""#{{
  set text(size: 8pt)
  set par(justify: false)
  [#figure(
  table(
    columns: (7.2em, 5.5em, auto, auto, 8.2em, auto, auto, auto),
    align: (left, left, right, right, center, right, right, right),
    column-gutter: 0em,
    stroke: none,
    table.hline(),
    table.header(
      [*Rule*], [*$lambda_nu$*], [*$Delta$CPI*], [*Median*], [*68% band*], [*$P_(1\\/2)$*],
      [*$Delta$FR007*], [*$max |tilde(nu)| \\/ sigma$*],
    ),
    table.hline(stroke: 0.5pt),
    {body},
    table.hline(),
  ),
  caption: [The shock-size penalty: policy-induced effects, 2023–2025 averages (pp). Columns as in @tab:cf-summary; posterior bands are not computed for $lambda_nu = 0.1$.{RULE_NOTE}],
)<tab:cf-penalty>]
}}
"""


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cf_summary_s2022.typ").write_text(summary_table("2022", "tab:cf-summary"))
    (OUT / "cf_summary_s2025.typ").write_text(summary_table("2025", "tab:cf-summary-2025"))
    (OUT / "cf_robustness_s2022.typ").write_text(robustness_table())
    (OUT / "cf_penalty.typ").write_text(penalty_table())
    print("Wrote", *sorted(p.name for p in OUT.glob("*.typ")))
