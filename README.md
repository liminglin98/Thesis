# Rule-Based Monetary Policy in China

**A semi-structural counterfactual analysis of the 2023–2025 disinflation**

Liming Lin · Master's thesis, Sciences Po, 2026 · [📄 Read the paper (PDF)](Rule-Based%20Monetary%20Policy%20in%20China.pdf) · [Slides](thesis_slides.pdf)

## Abstract

Since 2023, Chinese CPI inflation has hovered near zero, persistently undershooting the targets set in the annual Government Work Report (GWR). This paper applies the empirics-only counterfactual framework of Caravello, McKay and Wolf (2026) to ask what would have happened to Chinese inflation, output and the exchange rate if the People's Bank of China had followed an explicit targeting rule over this period.

Two sets of impulse responses to monetary policy shocks are combined with a 7-variable Bayesian VAR baseline projection. One set is identified from a narrative policy-rule residual on the 7-day interbank repo rate (FR007); the other from high-frequency FR007 surprises on policy-event dates. A stacked least-squares solver then recovers the joint shock sequence that best implements alternative targeting rules.

The headline finding is a persistent gap between counterfactual CPI paths and the GWR targets, even under strict targeting. The gap points to three forces operating together:
- a multi-objective tradeoff, especially around exchange-rate stabilization;
- obstacles to conventional rate-based transmission;
- a likely post-COVID shift in inflation dynamics.

**Keywords:** monetary policy, counterfactuals, China, inflation targeting, sufficient statistics · **JEL:** E52, E58, E31

## Method in one picture

```text
 BVAR baseline forecast  ─┐
 (7 vars, Minnesota prior)│
                          ├─►  min_ν  λπ‖π̃−π*‖² + λy‖ỹ−y*‖² + λi‖Δĩ‖² + λe‖ẽ‖²
 Narrative FR007 IRFs ────┤        with  x̃ = x_base + Θ_x ν   (x = π, y, i, e)
 HFI FR007 IRFs ──────────┘        →  counterfactual paths under GWR-target rules
```

## Repository structure

```text
.
├── Rule-Based Monetary Policy in China.typ / .pdf   # Paper (Typst source + compiled PDF)
├── thesis_slides.tex / .pdf                          # Defense slides (Beamer)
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

Requirements: Python ≥ 3.10 (`pandas numpy scipy matplotlib openpyxl akshare`; AkShare downloads FR007, the CNY central parity, M2 and FAI), Julia ≥ 1.10 (`CSV DataFrames Plots GLM StatsModels ShiftedArrays CovarianceMatrices Distributions`), and Typst ≥ 0.13 for the paper.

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

## Status and known issues

This is the thesis as submitted (May 2026), with a post-submission review in progress. Known issues being addressed:
- The joint counterfactual allows policy shocks only within the 24-month IRF horizon (25 of 36 months).
- Exchange-rate labels in some figures read "NEER"; the series is the BIS *real* effective rate.

## Citation

```bibtex
@mastersthesis{Lin2026RuleBased,
  author = {Lin, Liming},
  title  = {Rule-Based Monetary Policy in China: A Semi-Structural Counterfactual Analysis},
  school = {Sciences Po},
  year   = {2026}
}
```

## License

Code: MIT (see `LICENSE`). Paper, slides, and figures: © Liming Lin, all rights reserved.
