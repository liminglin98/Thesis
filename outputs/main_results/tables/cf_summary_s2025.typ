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
    table.cell(rowspan: 3)[Full], [Main], [+0.09], [+0.25], [#box[\[+0.05, +0.60\]]], [0.07], [+0.21], [−0.14], [1.2],
    [Ease-only], [+0.11], [+0.15], [#box[\[0.00, +0.49\]]], [0.04], [0.00], [+0.13], [1.1],
    [No puzzle], [−0.02], [+0.03], [#box[\[−0.02, +0.21\]]], [0.00], [+0.20], [−0.45], [0.8],
    table.cell(rowspan: 3)[CPI + GDP], [Main], [+0.89], [+0.91], [#box[\[+0.29, +1.40\]]], [0.55], [+1.34], [−0.34], [1.6],
    [Ease-only], [+0.17], [+0.25], [#box[\[0.00, +0.71\]]], [0.12], [0.00], [+0.20], [1.3],
    [No puzzle], [−0.03], [+0.11], [#box[\[−0.01, +0.42\]]], [0.00], [+0.45], [−0.41], [0.9],
    table.cell(rowspan: 3)[CPI only], [Main], [+1.27], [+1.29], [#box[\[+0.71, +1.49\]]], [0.79], [+1.96], [−0.40], [1.1],
    [Ease-only], [+0.66], [+0.77], [#box[\[+0.21, +1.18\]]], [0.46], [0.00], [+0.98], [0.9],
    [No puzzle], [+0.17], [+0.39], [#box[\[+0.14, +0.58\]]], [0.00], [−1.13], [+0.81], [0.7],
    table.hline(),
  ),
  caption: [Policy-induced effects, 2023–2025 averages (pp), BVAR and IRFs estimated on 2002–2025. $Delta$ is the counterfactual minus the BVAR baseline. $Delta$CPI, $Delta$FR007 and $Delta$GDP are from the point-estimate solve; the median and 68% band re-solve the counterfactual for each of the paired IRF posterior draws. The CPI gap (GWR target minus baseline CPI) is 1.63pp; $P_(1\/2)$ is the posterior probability that $Delta$CPI closes at least half of it. *Main*: unrestricted solve. *Ease-only*: policy-induced FR007 deviation $<= 0$ in months with baseline CPI below target. *No puzzle*: leading positive horizons of the CPI IRFs set to zero. Last column: largest recovered shock relative to the historical standard deviation of its series. Rules: *Full* = CPI + GDP + REER; *CPI + GDP*; *CPI only* (@sec:loss).],
)<tab:cf-summary-2025>]
}
