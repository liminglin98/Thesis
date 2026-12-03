#{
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
      [*Rule*], [*Spec*], [*$Delta$CPI*], [*Median*], [*68% band*], [*$P_(1\/2)$*],
      [*$Delta$FR007*], [*$Delta$GDP*], [*$max |tilde(nu)| \/ sigma$*],
    ),
    table.hline(stroke: 0.5pt),
    table.cell(rowspan: 3)[Full], [Main], [+0.04], [+0.10], [#box[\[−0.01, +0.34\]]], [0.05], [+0.12], [−0.15], [1.8],
    [Ease-only], [+0.08], [0.00], [#box[\[0.00, +0.04\]]], [0.01], [−0.02], [+0.10], [3.8],
    [No puzzle], [−0.04], [0.00], [#box[\[−0.06, +0.09\]]], [0.00], [+0.12], [−0.18], [1.0],
    table.cell(rowspan: 3)[CPI + GDP], [Main], [+0.13], [+0.29], [#box[\[−0.06, +0.82\]]], [0.31], [+0.53], [−0.68], [5.6],
    [Ease-only], [+0.15], [0.00], [#box[\[0.00, +0.07\]]], [0.02], [−0.03], [+0.19], [7.1],
    [No puzzle], [−0.18], [−0.03], [#box[\[−0.18, +0.30\]]], [0.04], [+0.49], [−0.65], [4.2],
    table.cell(rowspan: 3)[CPI only], [Main], [+0.52], [+0.68], [#box[\[+0.27, +0.98\]]], [0.63], [−0.20], [+0.79], [25.0],
    [Ease-only], [+0.52], [0.00], [#box[\[0.00, +0.57\]]], [0.17], [−0.20], [+0.79], [25.0],
    [No puzzle], [+0.12], [+0.31], [#box[\[+0.14, +0.42\]]], [0.00], [−0.29], [+0.20], [11.5],
    table.hline(),
  ),
  caption: [Policy-induced effects, 2023–2025 averages (pp), BVAR and IRFs estimated on 2002–2022. $Delta$ is the counterfactual minus the BVAR baseline. $Delta$CPI, $Delta$FR007 and $Delta$GDP are from the point-estimate solve, with one narrative and one HFI shock dated January 2023; the median and 68% band re-solve the counterfactual for each of the paired IRF posterior draws. The CPI gap (GWR target minus baseline CPI) is 1.10pp; $P_(1\/2)$ is the posterior probability that $Delta$CPI closes at least half of it. *Main*: unrestricted solve. *Ease-only*: policy-induced FR007 deviation $<= 0$ in months with baseline CPI below target. *No puzzle*: leading positive horizons of the CPI IRFs set to zero. Last column: largest recovered shock relative to the standard deviation of that identified shock (@sec:loss). Rules: *Full* = CPI + GDP + REER; *CPI + GDP*; *CPI only* (@sec:loss).],
)<tab:cf-summary>]
}
