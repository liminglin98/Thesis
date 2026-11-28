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
    table.cell(rowspan: 3)[Full], [Main], [−0.06], [+0.12], [#box[\[−0.07, +0.44\]]], [0.10], [+0.51], [−0.71], [0.9],
    [Ease-only], [+0.03], [+0.06], [#box[\[−0.02, +0.29\]]], [0.05], [0.00], [−0.01], [1.0],
    [No puzzle], [−0.07], [−0.03], [#box[\[−0.11, +0.16\]]], [0.01], [+0.52], [−0.81], [0.7],
    table.cell(rowspan: 3)[CPI + GDP], [Main], [+0.52], [+0.60], [#box[\[+0.08, +1.00\]]], [0.53], [+1.15], [−0.86], [1.5],
    [Ease-only], [+0.04], [+0.13], [#box[\[−0.06, +0.53\]]], [0.15], [0.00], [−0.03], [1.3],
    [No puzzle], [−0.12], [+0.01], [#box[\[−0.13, +0.31\]]], [0.03], [+0.85], [−0.79], [1.0],
    table.cell(rowspan: 3)[CPI only], [Main], [+0.73], [+0.79], [#box[\[+0.39, +0.98\]]], [0.73], [+1.45], [−0.88], [0.8],
    [Ease-only], [+0.34], [+0.48], [#box[\[+0.12, +0.76\]]], [0.42], [0.00], [+0.38], [0.6],
    [No puzzle], [+0.13], [+0.26], [#box[\[+0.09, +0.37\]]], [0.00], [−0.39], [+0.50], [0.5],
    table.hline(),
  ),
  caption: [Policy-induced effects, 2023–2025 averages (pp), BVAR and IRFs estimated on 2002–2022. $Delta$ is the counterfactual minus the BVAR baseline. $Delta$CPI, $Delta$FR007 and $Delta$GDP are from the point-estimate solve; the median and 68% band re-solve the counterfactual for each of the paired IRF posterior draws. The CPI gap (GWR target minus baseline CPI) is 1.10pp; $P_(1\/2)$ is the posterior probability that $Delta$CPI closes at least half of it. *Main*: unrestricted solve. *Ease-only*: policy-induced FR007 deviation $<= 0$ in months with baseline CPI below target. *No puzzle*: leading positive horizons of the CPI IRFs set to zero. Last column: largest recovered shock relative to the historical standard deviation of its series. Rules: *Full* = CPI + GDP + REER; *CPI + GDP*; *CPI only* (@sec:loss).],
)<tab:cf-summary>]
}
