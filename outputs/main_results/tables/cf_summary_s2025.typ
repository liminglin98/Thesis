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
    table.cell(rowspan: 3)[Full], [Main], [+0.16], [+0.17], [#box[\[+0.03, +0.43\]]], [0.02], [+0.05], [+0.15], [5.1],
    [Ease-only], [0.00], [0.00], [#box[\[0.00, +0.08\]]], [0.00], [0.00], [0.00], [0.0],
    [No puzzle], [0.00], [+0.03], [#box[\[−0.01, +0.13\]]], [0.00], [+0.04], [+0.05], [2.3],
    table.cell(rowspan: 3)[CPI + GDP], [Main], [+0.25], [+0.43], [#box[\[+0.06, +1.03\]]], [0.26], [+0.42], [−0.27], [6.3],
    [Ease-only], [0.00], [0.00], [#box[\[0.00, +0.13\]]], [0.01], [0.00], [0.00], [0.0],
    [No puzzle], [−0.07], [+0.06], [#box[\[−0.05, +0.36\]]], [0.00], [+0.30], [−0.22], [3.7],
    table.cell(rowspan: 3)[CPI only], [Main], [+1.02], [+1.10], [#box[\[+0.50, +1.48\]]], [0.69], [−0.25], [+1.75], [35.6],
    [Ease-only], [0.00], [0.00], [#box[\[0.00, +0.80\]]], [0.16], [0.00], [0.00], [0.0],
    [No puzzle], [+0.19], [+0.47], [#box[\[+0.22, +0.67\]]], [0.00], [−0.13], [+2.12], [48.4],
    table.hline(),
  ),
  caption: [Policy-induced effects, 2023–2025 averages (pp), BVAR and IRFs estimated on 2002–2025. $Delta$ is the counterfactual minus the BVAR baseline. $Delta$CPI, $Delta$FR007 and $Delta$GDP are from the point-estimate solve, with one narrative and one HFI shock dated January 2023; the median and 68% band re-solve the counterfactual for each of the paired IRF posterior draws. The CPI gap (GWR target minus baseline CPI) is 1.63pp; $P_(1\/2)$ is the posterior probability that $Delta$CPI closes at least half of it. *Main*: unrestricted solve. *Ease-only*: policy-induced FR007 deviation $<= 0$ in months with baseline CPI below target. *No puzzle*: leading positive horizons of the CPI IRFs set to zero. Last column: largest recovered shock relative to the standard deviation of that identified shock (@sec:loss). Rules: *Full* = CPI + GDP + REER; *CPI + GDP*; *CPI only* (@sec:loss).],
)<tab:cf-summary-2025>]
}
