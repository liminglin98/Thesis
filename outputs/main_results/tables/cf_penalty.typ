#{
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
      [*Rule*], [*$lambda_nu$*], [*$Delta$CPI*], [*Median*], [*68% band*], [*$P_(1\/2)$*],
      [*$Delta$FR007*], [*$max |tilde(nu)| \/ sigma$*],
    ),
    table.hline(stroke: 0.5pt),
    table.cell(colspan: 8)[_Sample 2002–2022_],
    [Full], [0 (main)], [+0.04], [+0.10], [#box[\[−0.01, +0.34\]]], [0.05], [+0.12], [1.8],
    [Full], [0.1], [+0.04], [–], [–], [–], [+0.13], [1.5],
    [Full], [1], [+0.03], [+0.06], [#box[\[−0.02, +0.24\]]], [0.02], [+0.13], [1.0],
    [CPI + GDP], [0 (main)], [+0.13], [+0.29], [#box[\[−0.06, +0.82\]]], [0.31], [+0.53], [5.6],
    [CPI + GDP], [0.1], [+0.12], [–], [–], [–], [+0.53], [4.7],
    [CPI + GDP], [1], [+0.07], [+0.13], [#box[\[−0.09, +0.63\]]], [0.19], [+0.42], [2.9],
    [CPI only], [0 (main)], [+0.52], [+0.68], [#box[\[+0.27, +0.98\]]], [0.63], [−0.20], [25.0],
    [CPI only], [0.1], [+0.12], [–], [–], [–], [+0.15], [5.3],
    [CPI only], [1], [+0.03], [+0.20], [#box[\[+0.04, +0.54\]]], [0.16], [+0.12], [1.2],
    table.cell(colspan: 8)[_Sample 2002–2025_],
    [Full], [0 (main)], [+0.16], [+0.17], [#box[\[+0.03, +0.43\]]], [0.02], [+0.05], [5.1],
    [Full], [0.1], [+0.12], [–], [–], [–], [+0.07], [3.7],
    [Full], [1], [+0.06], [+0.10], [#box[\[+0.01, +0.29\]]], [0.01], [+0.10], [1.5],
    [CPI + GDP], [0 (main)], [+0.25], [+0.43], [#box[\[+0.06, +1.03\]]], [0.26], [+0.42], [6.3],
    [CPI + GDP], [0.1], [+0.22], [–], [–], [–], [+0.43], [5.1],
    [CPI + GDP], [1], [+0.13], [+0.22], [#box[\[+0.01, +0.75\]]], [0.14], [+0.34], [2.8],
    [CPI only], [0 (main)], [+1.02], [+1.10], [#box[\[+0.50, +1.48\]]], [0.69], [−0.25], [35.6],
    [CPI only], [0.1], [+0.28], [–], [–], [–], [+0.21], [8.5],
    [CPI only], [1], [+0.08], [+0.31], [#box[\[+0.06, +0.85\]]], [0.17], [+0.16], [1.9],
    table.hline(),
  ),
  caption: [The shock-size penalty: policy-induced effects, 2023–2025 averages (pp). Columns as in @tab:cf-summary; posterior bands are not computed for $lambda_nu = 0.1$. Rules: *Full* = CPI + GDP + REER; *CPI + GDP*; *CPI only* (@sec:loss).],
)<tab:cf-penalty>]
}
