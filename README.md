# Rule-Based Monetary Policy in China: An Empirics-Only Counterfactual Analysis

Liming Lin · Master's thesis, Sciences Po, 2026 · [📄 Read the paper (PDF)](Rule-Based%20Monetary%20Policy%20in%20China.pdf) · [Slides](thesis_slides.pdf)

## Abstract

Since 2023, Chinese CPI inflation has hovered near zero, persistently undershooting the targets set in the annual Government Work Report (GWR). This paper applies the sufficient-statistics approach of McKay and Wolf (2023) and Caravello, McKay and Wolf (2026) to measure how much of that shortfall interest-rate policy could have closed had the People's Bank of China followed an explicit targeting rule over 2023–2025. Two sets of impulse responses to shocks to the 7-day interbank repo fixing rate (FR007), one identified from a narrative policy-rule residual and one from high-frequency surprises on policy announcement dates, are combined with a Bayesian VAR baseline projection. The two shocks, both dated January 2023, are chosen to approximate alternative targeting rules as closely as possible. Under a rule that reflects the PBoC's multiple objectives (inflation, output, and exchange-rate stability), rate policy would have raised average CPI by about 0.1pp (posterior median; 68% band −0.01 to +0.34pp), against a 1.1pp gap between the target and the baseline forecast. The posterior probability of closing even half of that gap is about 5%. Narrower rules deliver larger gains only with policy shocks far outside historical experience, either a sharp tightening that exploits a short-run positive response of CPI or large offsetting shocks. With this price puzzle removed, no rule closes half of the gap, even at the 95th percentile of the posterior.

**Keywords:** monetary policy, counterfactuals, China, inflation targeting, sufficient statistics · **JEL:** E52, E58, E31

## Main results

Effects are policy-induced (counterfactual minus baseline), averaged over 2023–2025.

- **Full specification (CPI, GDP and exchange rate):** CPI rises by 0.10pp at the posterior median (68% band −0.01 to +0.34pp), against a 1.1pp gap between the GWR target and the baseline forecast. The posterior probability of closing even half of that gap is about 0.05.
- **Narrower rules:** the posterior median is 0.29pp (CPI + GDP) and 0.68pp (CPI only), but the shocks required are 5.6 and 25 historical standard deviations, so these are not credible as policy.
- **Price-puzzle diagnostics:** under an ease-only restriction the median effect is zero. With the positive short-run CPI response removed, no rule closes half of the gap, even at the 95th percentile.

How to read these numbers:
- They are conditional on pre-2023 transmission.
- The baseline forecast already overpredicts realized CPI inflation by about 1.4pp, a shortfall the counterfactual cannot reach by construction.
- The full specification raises FR007 by about 0.6pp in January 2023, fading afterwards, because the baseline overpredicts GDP growth relative to the target. This is not evidence that realized policy was too loose.

## Method in one picture

```text
 BVAR baseline forecast  ─┐
 (7 vars, Minnesota prior)│
                          ├─►  min_ν  λπ‖π̃−π*‖² + λy‖ỹ−y*‖² + λi‖Δĩ‖² + λe‖Πe ν‖²
 Narrative FR007 IRF ─────┤        with  x̃ = x_base + Πx ν   (x = π, y, i, e),  ν = (ν_N, ν_H)
 HFI FR007 IRF ───────────┘        →  counterfactual paths under GWR-target rules
```

The two policy shocks are dated at the forecast date, January 2023, as in McKay–Wolf and Caravello–McKay–Wolf. A variant that penalizes shock size is reported as a robustness check. The exchange-rate term penalizes only policy-induced movements of the real effective exchange rate. The loss is evaluated over 2023–2025 plus twelve further months.

## Repository structure

```text
.
├── Rule-Based Monetary Policy in China.typ / .pdf   # Paper (Typst source + compiled PDF)
├── thesis_slides.pdf                                 # Slides
├── reference.bib
├── Data/
│   ├── raw/        # Public source data (NBS, FRED, BIS, FRBSF CCAT, PBoC); licensed files excluded
│   └── derived/    # Datasets produced by the Python pipeline
├── src/
│   ├── python/     # Data construction (monthly GDP, policy-rule data, HFI events)
│   └── julia/      # BVAR, shock identification, IV-SVAR IRFs, counterfactuals
└── outputs/        # Figures used in the paper (main_results, diagnostics, robustness, figures)
```

## Reproducing the results

Requirements: Python ≥ 3.10 (`pandas numpy scipy matplotlib openpyxl akshare`; AkShare downloads FR007, the CNY central parity, M2 and FAI), Julia ≥ 1.10 (`CSV DataFrames Plots GLM StatsModels ShiftedArrays CovarianceMatrices Distributions OSQP`), and Typst ≥ 0.13 for the paper.

```bash
python src/python/run_all.py      # 1. build Data/derived/*
julia  src/julia/run_all.jl       # 2. BVAR → narrative & HFI IRFs → counterfactuals (writes outputs/)
typst compile "Rule-Based Monetary Policy in China.typ"   # 3. paper
```

| Stage | Script | Output |
|---|---|---|
| Monthly GDP (Stock–Watson distribution) | `prep_monthly_gdp.py` | `gdp_monthly_df.csv` |
| Policy-rule data | `prep_narrative.py` | `romer_china_data.csv` |
| BVAR panel | `prep_longterm.py` | `china_longterm_data.csv` |
| HFI events | `prep_hfi.py` | `hfi_core_data.csv` |
| Baseline BVAR | `LTP.jl` | baseline forecasts |
| Narrative shocks + IRFs | `RRShocks_monthly.jl` | narrative IRFs, policy-rule table |
| HFI shocks + IRFs | `HFIShocks.jl` | HFI IRFs |
| Counterfactuals | `Counterfactual.jl` | `outputs/main_results/` |

Robustness variants (CMPI, government spending) are in the `*_cmpi*.jl` and `*_govspend.jl` scripts. Estimation samples are set in `src/julia/common.jl`:
- main samples: `2022` (2002–2022, primary) and `2025` (2002–2025);
- subsamples: `seg_2002_2015` and `seg_2015_2022`.

Intermediate `.jls` objects are not tracked; step 2 regenerates them.

## Data availability

Most inputs are public and included in `Data/raw/`:
- NBS monthly and annual series;
- FRED (US IP, BIS real effective exchange rate `RBCNBIS`);
- the FRBSF China Cyclical Activity Tracker;
- the Atlanta Fed / Chen–Ren–Zha data;
- PBoC open-market-operation and repo-rate histories.

Three inputs come from **Wind** and cannot be redistributed. They are therefore not in the repository:

| File expected in `Data/raw/` | Content | Used for |
|---|---|---|
| `利率互换_FR007_1年5年.xlsx` | FR007 interest-rate swap curve (1Y, 5Y) | HFI robustness |
| `经济日历/YYYYMM.xlsx` | Wind economic calendar, 2005–2026 | HFI / macro-release overlap table |
| `中国_CPI_居住_租赁房房租_当月同比.xlsx` | CPI rent sub-index | CPI-housing appendix |

Users with Wind access can export these series under the same file names. The main results do not depend on them.

## Version

This is a revised version (December 2026) of the master's thesis submitted in May 2026. Among other changes, it dates the policy shocks at the forecast date, adds a twelve-month post-window with 48-month impulse responses, and the price-puzzle diagnostics, so its results differ from the submitted version.

## Citation

```bibtex
@mastersthesis{Lin2026RuleBased,
  author = {Lin, Liming},
  title  = {Rule-Based Monetary Policy in China: An Empirics-Only Counterfactual Analysis},
  school = {Sciences Po},
  year   = {2026}
}
```

## License

Code: MIT (see `LICENSE`). Paper, slides, and figures: © Liming Lin, all rights reserved.
