// Slides for "Rule-Based Monetary Policy in China". Build: typst compile thesis_slides.typ

#set document(title: "Rule-Based Monetary Policy in China (slides)", author: "Liming Lin")

#let spblue = rgb(0, 51, 102)
#let spred = rgb(180, 30, 50)
#let spgray = rgb(100, 100, 100)

#set page(width: 16cm, height: 9cm, margin: (x: 0.7cm, top: 1.45cm, bottom: 0.55cm))
#set text(font: ("New Computer Modern", "Noto Serif CJK SC"), size: 10pt, lang: "en")
#set par(leading: 0.55em, spacing: 0.9em)
#set list(spacing: 0.6em, indent: 0.2em)
#set math.equation(numbering: none)
#show math.equation.where(block: true): set block(spacing: 0.6em)

// ---------- helpers ----------
#let main-end = <main-end>

#let slide(title, body, anchor: none, size: 10pt) = {
  pagebreak(weak: true)
  place(top + left, dx: -0.7cm, dy: -1.45cm, block(
    width: 16cm, height: 1.05cm, fill: spblue, inset: (x: 0.7cm),
    align(left + horizon, text(fill: white, size: 13pt, weight: "bold", title)),
  ))
  place(bottom + right, dy: 0.38cm, context {
    let n = counter(page).get().first()
    let last = counter(page).at(query(main-end).first().location()).first()
    if n <= last { text(size: 7pt, fill: spgray)[#n / #last] }
  })
  if anchor != none [#metadata(none) #label(anchor)]
  set text(size: size)
  body
}

#let button(target, body) = link(label(target), box(
  fill: spblue.lighten(88%), radius: 2pt, inset: (x: 4pt, y: 2pt), baseline: 2pt,
  text(size: 7pt, fill: spblue)[#sym.triangle.filled.small.r #body],
))
#let back(target, body: [back]) = button(target, body)
#let note(body) = text(size: 7.5pt, fill: spgray, body)

#let fig(path, height: 100%, caption: none) = align(center, {
  image(path, width: 100%, height: height, fit: "contain")
  if caption != none { v(-0.4em); note(emph(caption)) }
})

// ---------- title ----------
#page(margin: (x: 1.2cm, y: 1cm))[
  #v(1fr)
  #text(size: 19pt, weight: "bold", fill: spblue)[Rule-Based Monetary Policy in China]

  #text(size: 12pt)[An Empirics-Only Counterfactual Analysis]
  #v(0.2em)
  #line(length: 100%, stroke: 1.2pt + spred)
  #v(0.2em)
  Liming Lin

  Sciences Po Paris \
  #text(size: 9pt)[Supervisor: Paul Bouscasse \ Jury: Paul Bouscasse, Axelle Ferrière]

  #text(size: 9pt, fill: spgray)[May 2026, revised November 2026]
  #v(1fr)
]

#slide[Menu][
  #v(0.5em)
  #set enum(spacing: 1.1em)
  + Motivation and Question
  + Methodology
  + Results
  + Limitations and Extensions
  + Appendix
]

// ---------- motivation ----------
#slide[Motivation][
  *The puzzle.* Since 2023, Chinese CPI inflation has hovered near zero, persistently undershooting the official targets set in the annual Government Work Report (GWR).

  - GWR CPI targets 2023--2025: *3%, 3%, 2%*
  - Realized CPI YoY 2023--2025: roughly *0%*
  - Xi's speech at the 2024 Central Economic Work Conference first introduced the phrase "a reasonable rebound in the price level" (物价合理回升); the 2025 CEWC explicitly tied this objective to the conduct of monetary policy.

  *The question.* What would have happened to the Chinese economy if the PBoC had strictly followed some form of rule-based policy during this period?

  *Why it matters.*
  - Quantifies the policy gap: how far was actual policy from target-consistent policy?
  - Tests whether conventional interest rate policy is even capable of closing the inflation gap, given China's transmission mechanism.
]

// ---------- methodology ----------
#let step(body, color: spblue) = block(
  width: 100%, height: 1.9cm, radius: 3pt, inset: 6pt,
  fill: color.lighten(92%), stroke: 1pt + color,
  align(center + horizon, body),
)
#let down = align(center, text(size: 14pt, fill: spgray)[#sym.arrow.b])

#slide[Methodology Roadmap][
  Following Caravello, McKay & Wolf (2026), the empirics-only counterfactual requires *four building blocks*:
  #v(0.8em)
  #grid(
    columns: (1fr, 1fr, 1fr), column-gutter: 0.7cm, row-gutter: 5pt,
    step[*(1) Narrative shocks* \ #text(size: 8pt)[Chen et al. (2025), Miranda-Agrippino et al. (2026) policy rule residuals]],
    step[*(2) HFI shocks* \ #text(size: 8pt)[Daily FR007 surprises on policy event dates]],
    step[*(3) Baseline projections* \ #text(size: 8pt)[Reduced-form VAR with 7 variables and a Minnesota prior]],
    down, down, down,
    grid.cell(colspan: 3, align: center, box(width: 62%, step(color: spred)[
      *(4) Counterfactual* \ #text(size: 8pt)[Loss-function optimization over the 2D shock space]
    ])),
  )
]

#slide[Methodology Roadmap Explanation][
  #v(0.4em)
  - Blocks (1) and (2) provide *two distinct empirical IRFs* of the Chinese economy to monetary policy shocks: the policy "treatments" whose linear combinations span the feasible policy space.
  - Block (3) provides the *baseline projection* of where the economy goes absent any policy intervention.
  - Block (4) solves for the shock sequence that moves the baseline toward alternative paths, subject to a multi-objective loss function.
  - Using the framework of Caravello et al. (2026), instead of traditional counterfactuals based on structural models like DSGE, avoids strong assumptions about the underlying economic structure, which matters given the unique features of the Chinese institutional and economic environment.
]

#slide([Narrative Shocks: Estimated Policy Rule], anchor: "slide-rr", size: 9.5pt)[
  *Specification.* A monthly policy rule for the 7-day interbank repo rate (FR007), combining elements from Chen, Xiao & Zha (2025) and Miranda-Agrippino, Nenova & Rey (2026):

  $ "FR007"_t = alpha &+ rho dot "FR007"_(t-1) + beta_pi dot "cpi_gap"_(t-1) \
    &+ beta_y^+ dot "gap_pos"_(t-1) + beta_y^- dot "gap_neg"_(t-1) + beta_e dot "fx_gap"_(t-1) + epsilon_t^"MP" $

  *Variable definitions.*
  - $"cpi_gap"_t = pi_t - pi^*_t$, where $pi^*_t$ is the annual CPI target from the Government Work Report
  - $"gdp_gap"_t = g_t - g^*_t$, where $g_t$ is a proxy for monthly real GDP YoY (see appendix: #button("app-gdp")[Stock--Watson construction]) and $g^*_t$ is the GWR growth target
  - $"gap_pos"_t$, $"gap_neg"_t$: asymmetric split of the GDP gap around a 1pp threshold (see appendix: #button("app-regime")[regime-switch motivation])
  - $"fx_gap"_t$: post-2006 indicator (when the fixed exchange rate regime ended) interacted with the change in the central parity rate and the spot--parity deviation
]

#slide([Narrative Shocks: Identification and Rationale], anchor: "slide-rr2")[
  *Identification.* The residual $hat(epsilon)_t^"MP"$ isolates the unsystematic component of FR007 movements: the narrative monetary policy shock series. #button("app-rrfit")[actual vs. predicted FR007]

  *Why this hybrid specification?*
  - Chen, Xiao & Zha (2025) kept FR007 as the dependent variable but excluded the exchange rate; Miranda-Agrippino et al. (MANR, 2026) added the foreign exchange term but used a Composite Monetary Policy Indicator (CMPI) on the left-hand side. #button("app-cmpi-fr007")[CMPI vs. FR007]
  - We retain FR007 (the actual market rate that anchors HFI surprises downstream) while adopting MANR's FX specification and the lagged gap terms, which mechanically make the policy rule forward-looking.

  The impulse responses to these shocks (also the later HFI shocks and baseline projections) are estimated using a Bayesian SVAR approach with a Minnesota-type prior following Giannone, Lenza & Primiceri (2015), as adopted by MANR as well. #button("app-narr-irf")[Narrative shock IRFs]
]

#slide([High-Frequency Shocks: FR007 on Policy Event Dates], anchor: "slide-hfi")[
  *Identification strategy.* Following Das & Song (2023), we identify monetary policy surprises as the daily close-to-close change in FR007 around dates on which the PBoC announces a change to one of its core policy instruments:

  $ "shock"_t = ("FR007"_t - "FR007"_(t-1)) dot bold(1){t in cal(E)} $

  where $cal(E)$ is the set of policy event dates.

  *Core policy instruments tracked.* PBoC event dates are collected via Wind:
  - 7-day reverse repo rate (OMO): the primary short-term policy rate post-2016
  - 1-year Medium-term Lending Facility (MLF): introduced 2014, principal medium-term policy tool
  - 1-year Loan Prime Rate (LPR): replaced the benchmark lending rate as the loan pricing anchor in August 2019
  - Reserve Requirement Ratio for large financial institutions (RRR)
  - Benchmark deposit and lending rates (pre-2015 era, before rate liberalization)
]

#slide[High-Frequency Shocks: Identification and Rationale][
  *Rationale.* Only dates on which the PBoC changes one of these instruments are recorded. The PBoC makes announcements for certain tools like OMO on a regular basis; these cluster in the later years of the sample and do not necessarily reflect a change in the policy stance.

  *Limitations.* Das & Song used the 1-year interest rate swap (IRS) on FR007 instead of FR007 itself, to better capture the reaction of financial markets. Access to these data, and to more detailed hourly data, has not been granted.

  PBoC announcements also fall on the same day as other events, such as macroeconomic data releases or announcements by the fiscal authority, which we want to revisit if data become available.

  #v(0.3em)
  #button("app-hfi-series")[monthly HFI shock series] #h(0.5em)
  #button("app-hfi-irf")[HFI IRFs] #h(0.5em)
  #button("app-hfi-compare")[IRF comparison: any vs. rate-change only]
]

#slide([Reduced-Form Long-Term Projection: Bayesian VAR], size: 9.5pt)[
  *Specification.* A 7-variable monthly BVAR with $p = 6$ lags:

  $ y_t = c + sum_(ell=1)^6 A_ell y_(t-ell) + sum_(k=1)^7 d_k D_t^("covid", k) + u_t, quad u_t tilde cal(N)(0, Sigma_u) $

  where $D_t^("covid", k)$ are monthly dummies for Jan--Apr 2020 and Jan--Mar 2021.

  *Variables in $y_t$ (BVAR ordering, monthly).*

  $ y_t = (g_t, "IP"_t, pi_t, i_t, m_t, e_t, y_t^"US")' $

  $g_t$: real GDP YoY; $"IP"_t$: industrial value added YoY; $pi_t$: CPI YoY; $i_t$: FR007; $m_t$: M2 YoY growth; $e_t$: RMB real effective exchange rate (REER) YoY; $y_t^"US"$: US industrial production YoY.

  Labor market variables were dropped because of quality and availability issues. Consumption, net exports and fixed asset investment were excluded because the monthly GDP proxy already uses them.
]

#slide([Reduced-Form Long-Term Projection], anchor: "slide-ltp2")[
  *Estimation samples.*
  - Monthly estimation with COVID dummies included in all runs.
  - $A_ell$ estimated on 2002--2022, and on 2002--2025.

  *Baseline projection.*
  $ hat(y)_(t^*+h) = hat(c) + sum_(ell=1)^6 hat(A)_ell hat(y)_(t^*+h-ell), quad h = 1, 2, dots, H = 120 $

  #button("app-gdp-compare")[forecast vs. actual (proxy) monthly GDP]

  Proposition 1 of Caravello et al. (2026) establishes the counterfactual's validity using the Wold representation of the data. In practice, we follow their approach and compute BVAR forecasts, which are equivalent to the Wold representation under invertibility.
]

// ---------- solver ----------
#slide([Solving the Counterfactual], size: 9.5pt)[
  *Inputs* from the earlier blocks: baseline paths $pi^"base", y^"base", i^"base"$ over a $T$-month window; transmission maps $M_pi, M_y, M_i, M_e$ linking narrative and HFI shocks to each variable; policy targets $pi^*$ and $y^*$.

  We solve for $tilde(nu) in RR^(2T)$, containing one narrative shock and one HFI shock each month. Counterfactual paths are baseline plus transmission:

  $ tilde(pi) = pi^"base" + M_pi tilde(nu), quad tilde(y) = y^"base" + M_y tilde(nu), quad tilde(i) = i^"base" + M_i tilde(nu) $

  *Loss function.* The shock sequence minimizes a combination of the following objectives:

  $ cal(L)(tilde(nu)) = lambda_pi norm(tilde(pi) - pi^*)^2 + lambda_y norm(tilde(y) - y^*)^2 + lambda_i norm(Delta tilde(i))^2 + lambda_e norm(M_e tilde(nu))^2 + lambda_nu norm(Sigma^(-1) tilde(nu))^2 $

  *Terms:* CPI-target miss, GDP-target miss, abrupt FR007 moves, policy-induced REER deviations, and shock size relative to its historical s.d. ($lambda_nu = 1$: keeps shocks within the historical range and stops narrative and HFI shocks from offsetting). The loss runs over 2023--2025 plus 12 months; discount factor 1, following Caravello et al.
]

#slide([Solving the Counterfactual], anchor: "slide-solve")[
  *Solution.* Paths are linear in $tilde(nu)$ and the loss is quadratic, so this is a stacked least-squares problem solved by one linear system:

  $ tilde(nu)^* = arg min_(tilde(nu)) cal(L)(tilde(nu)) = A_"stack" \\ b_"stack" $

  $ A_"stack" = mat(
      sqrt(lambda_pi) M_pi;
      sqrt(lambda_y) M_y;
      sqrt(lambda_i) D M_i;
      sqrt(lambda_e) M_e;
      sqrt(lambda_nu) Sigma^(-1)
    ), quad
    b_"stack" = mat(
      sqrt(lambda_pi) (pi^* - pi^"base");
      sqrt(lambda_y) (y^* - y^"base");
      sqrt(lambda_i) (d_"anchor" - D i^"base");
      0;
      0
    ) $

  Without the shock-size term, this is algebraically equivalent to the rule-satisfaction minimization $hat(A)_x tilde(x) + hat(A)_z tilde(z) = 0$ in Caravello et al. (2026), up to the sign convention on the shocks.

  #button("app-transmission")[Transmission map structure]
]

// ---------- results ----------
#slide([Headline Results: CPI + GDP + REER Targeting], anchor: "slide-cf")[
  #fig("outputs/main_results/2022/cnfctl_scenario_cpi_plus_gdp_plus_reer_2023_s2022.png", height: 6.15cm, caption: [Counterfactual paths using data until 2022])
  #note[All four penalties: $lambda_pi = lambda_y = lambda_i = lambda_e = 1$.]
]

#slide[Headline Results: CPI + GDP Targeting][
  #fig("outputs/main_results/2022/cnfctl_scenario_cpi_plus_gdp_targeting_2023_s2022.png", height: 6.15cm, caption: [Counterfactual paths using data until 2022])
  #note[CPI and GDP targeting with smoothness penalty: $lambda_pi = lambda_y = lambda_i = 1$.]
]

#slide[Headline Results: CPI Targeting][
  #fig("outputs/main_results/2022/cnfctl_scenario_cpi_targeting_2023_s2022.png", height: 5.5cm, caption: [Counterfactual paths using data until 2022])
  #note[Strict CPI targeting with a smoothness penalty on interest rate changes: $lambda_pi = lambda_i = 1$.]
  #h(1em) #button("app-cf2025")[Counterfactual paths using data until 2025]
]

#slide([Takeaways], size: 9.5pt)[
  *Effect on 2023--25 CPI, relative to the baseline* (gap: target $-$ baseline $= 1.1$pp)
  - *Full mandate (CPI + GDP + REER):* median $+0.12$pp (68%: $-0.07$ to $+0.44$); P(close half the gap) $approx 0.10$.
  - *Narrower rules:* $+0.5$ to $+0.7$pp, but only by _raising_ FR007 by 1.1--1.5pp: the optimizer exploits the short-run price puzzle.
  - *Puzzle-robust checks:* with the positive short-run CPI response set to zero, no rule closes more than $approx 45%$ of the gap, even at the 95th percentile. Under ease-only, the median effect is at most $+0.48$pp (CPI only).
  - *FX objective* disciplines the puzzle-driven tightening (REER appreciation 0.4pp vs. 3.4pp without it).

  *Caveats*
  - Baseline overpredicts realized CPI by $approx 1.4$pp: compare effects, not levels.
  - Full mandate mildly tightens because baseline GDP (6.05%) is above target; with wider COVID dummies this disappears and the CPI effect stays small.
  - Conditional on 2002--22 transmission; post-2015 IRFs are too imprecise to say more.
]

// ---------- limitations ----------
#slide[Limitations and Extensions][
  *1. Fiscal complexity*
  - Caravello et al. (2026) show that for the US, the empirics-only counterfactual is close to RANK/HANK models, but this relies on a unified fiscal--monetary stance. In China (provinces, LGFVs) and the euro area (member states, NGEU), IRFs average over heterogeneous fiscal actors, and the spanning argument is no longer clean.
  - Fiscal policy is also assumed fixed along the counterfactual monetary path. In China this is hard to defend: the 2014 budget law reform, LGFV debt swaps, the 2019 VAT cuts and the 2024 local-government debt resolution all shifted the fiscal stance materially within the sample.
]

#slide[Limitations and Extensions (cont'd)][
  *2. Data limitations*
  - Labor market data: no reliable high-frequency series for employment or wages, limiting the identification of real-activity channels.
  - Financial market data: Das & Song (2023) use the 1-year IRS on FR007 rather than FR007 itself for more precise identification; access to these data has not been granted yet.

  *3. Structural model of deflation*
  - A DSGE framework incorporating the balance-sheet recession channel, a liquidity trap at the zero lower bound and the debt-deflation spiral could structurally explain this episode and discipline the counterfactual exercise.
  - The euro area is the natural next laboratory: institutionally between the unified US benchmark and the Chinese case, and with the data quality needed to credibly identify the joint monetary--fiscal object.
]

#slide([Robustness: CMPI-Based Specification], anchor: "slide-cmpi", size: 9.5pt)[
  *Single-series counterfactual.* The method does not require two shock series; mathematically, a single series suffices. #button("app-transmission")[Transmission map]

  *IRFs are cleaner.* #button("app-cmpi-irf")[CMPI IRFs]
  - No positive initial response in GDP or industrial value added.
  - The price puzzle is much shorter: CPI turns negative within five months.
  - On-budget government spending (central and local) also falls. This could reflect higher debt-servicing costs or coordinated fiscal--monetary tightening; the IRFs cannot separate the two, and they miss off-budget spending.

  *Counterfactual.* #button("app-cmpi-cf")[CMPI counterfactual]
  - A price-puzzle diagnostic: full mandate $-0.18$pp CPI; CPI only $+0.53$pp with modest CMPI easing (implied FR007 change slightly positive).
  - Two caveats limit interpretation: a single shock series contains less information than the narrative + HFI pair, and a counterfactual CMPI path has no transparent policy interpretation.

  #metadata(none) <main-end>
]

// ---------- appendix ----------
#slide([Appendix: Asymmetric GDP Gap Specification], anchor: "app-regime")[
  *Construction.* Define the threshold indicator $bold(1)_t^- = bold(1){"gdp_gap"_t < 1}$, then split:

  $ "gap_pos"_t = "gdp_gap"_t dot (1 - bold(1)_t^-), quad "gap_neg"_t = "gdp_gap"_t dot bold(1)_t^- $

  *Motivation.* Following Chen, Ren & Zha (2018), the PBoC's response to growth is hypothesised to be asymmetric. MANR (2026) estimate this threshold at around 1pp, meaning that the PBoC tends to tolerate small overshoots in output.

  #back("slide-rr")
]

#slide([Appendix: Policy Rule Fit and Residuals], anchor: "app-rrfit")[
  *Left:* actual vs. predicted FR007 from the rule regression. *Right:* estimated residual series $hat(epsilon)_t^"MP"$, used as the narrative monetary policy shock.
  #v(0.5em)
  #grid(columns: (1fr, 1fr), column-gutter: 6pt,
    image("outputs/robustness/2025/FR007_fit_comparison.png", width: 100%, height: 4.8cm, fit: "contain"),
    image("outputs/robustness/2025/FR007_residuals_comparison.png", width: 100%, height: 4.8cm, fit: "contain"),
  )
  #back("slide-rr")
]

#slide([Appendix: Monthly GDP Construction], anchor: "app-gdp")[
  *Stock & Watson (2010) distribution method*, adapted to NBS quarterly GDP using the sum identity $Q_T = q_(3T-2) + q_(3T-1) + q_(3T)$, with monthly indicators: consumption, fixed asset investment, government spending and trade balance.

  #fig("outputs/diagnostics/gdp_quarterly_vs_proxy_monthly.png", height: 4.6cm)
  #back("slide-rr")
]

#slide([Appendix: Forecast vs. Actual (Proxy) Monthly GDP], anchor: "app-gdp-compare")[
  #fig("outputs/diagnostics/2022/bvar_gdp_forecast.png", height: 6.2cm)
  #back("slide-ltp2")
]

#slide([Appendix: Narrative Shock IRFs], anchor: "app-narr-irf")[
  #fig("outputs/main_results/2022/irf_bvar_iv_svar.png", height: 5.2cm)
  #note[The initial increase in CPI mirrors the results of MANR (2026), who attribute it to the large weight of housing-related costs (rents and owner-occupied equivalent) in the Chinese CPI: the residential sub-index rises more than headline CPI after a tightening.]

  #back("slide-rr2")
]

#slide([Appendix: HFI Shock IRFs], anchor: "app-hfi-irf")[
  #fig("outputs/main_results/2022/irf_hfi_shock_policy_change.png", height: 6.2cm)
  #back("slide-hfi")
]

#slide([Appendix: HFI Shocks, IRF Comparison], anchor: "app-hfi-compare")[
  *Blue:* IRFs to monetary policy shocks identified from FR007 surprises on _any_ PBoC policy announcement day. *Red:* IRFs using _rate-change-only_ dates.

  #fig("outputs/main_results/2022/irf_hfi_comparison.png", height: 4.9cm)
  #back("slide-hfi")
]

#slide([Appendix: HFI Monthly Shock Series], anchor: "app-hfi-series")[
  *Monthly aggregation.* Daily FR007 surprises are summed within each calendar month, yielding the monthly HFI shock series used in the counterfactual analysis.

  #fig("outputs/main_results/2022/hfi_shock_series.png", height: 4.9cm)
  #back("slide-hfi")
]

#slide([Appendix: CMPI vs. FR007], anchor: "app-cmpi-fr007")[
  *Specification choice.* Comparison of policy indicators' deviations using FR007 versus CMPI (MANR 2026).

  #fig("outputs/robustness/cmpi_vs_fr007.png", height: 4.5cm)
  #note[Retaining FR007 is also justified because it has enough variation, though less than the CMPI, to identify the narrative shocks, and it is more directly linked to the HFI shocks identified from FR007 surprises.]

  #back("slide-rr2")
]

#slide([Appendix: CMPI Shock IRFs (11-variable)], anchor: "app-cmpi-irf")[
  #fig("outputs/main_results/2022/irf_bvar_iv_svar_cmpi_govspend.png", height: 5.8cm, caption: [IRFs to a 1-unit CMPI shock, 11-variable BVAR, 2002--2022 sample])
  #back("slide-cmpi")
]

#slide([Appendix: CMPI-Based Counterfactual], anchor: "app-cmpi-cf")[
  #fig("outputs/main_results/2022/cnfctl_cmpi_scenario_2023_s2022.png", height: 5.8cm, caption: [Counterfactual paths using CMPI shocks, 2002--2022 sample])
  #back("slide-cmpi")
]

#slide([Appendix: Headline Results with Data Until 2025], anchor: "app-cf2025")[
  #fig("outputs/main_results/2025/cnfctl_scenario_2023_s2025.png", height: 5.8cm, caption: [Counterfactual paths using data until 2025])
  #back("slide-cf")
]

#slide([Appendix: Transmission Map Structure], anchor: "app-transmission", size: 9.5pt)[
  *FR007 specification.* For a three-month horizon ($T = 3$):

  $ Pi_pi = [ underbrace(mat(theta_0^N, 0, 0; theta_1^N, theta_0^N, 0; theta_2^N, theta_1^N, theta_0^N), "narrative")
    mid(|) underbrace(mat(theta_0^H, 0, 0; theta_1^H, theta_0^H, 0; theta_2^H, theta_1^H, theta_0^H), "HFI") ],
    quad tilde(nu) = mat(tilde(nu)_1^N; tilde(nu)_2^N; tilde(nu)_3^N; tilde(nu)_1^H; tilde(nu)_2^H; tilde(nu)_3^H) $

  *CMPI specification.* With a single shock series, the map reduces to $T times T$:

  $ Pi_pi^"CMPI" = underbrace(mat(theta_0^C, 0, 0; theta_1^C, theta_0^C, 0; theta_2^C, theta_1^C, theta_0^C), "CMPI shocks"),
    quad tilde(nu)^"CMPI" = mat(tilde(nu)_1^C; tilde(nu)_2^C; tilde(nu)_3^C) $

  #note[$Pi_pi^"CMPI"$ is $T times T$ (not $T times 2T$) and $tilde(nu)^"CMPI"$ is $T times 1$ (not $2T times 1$). All other maps follow the same reduction.]

  #back("slide-solve", body: [back to solver]) #h(1fr) #back("slide-cmpi", body: [back to CMPI])
]
