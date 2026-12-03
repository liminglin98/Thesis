#{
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
      [*Rule*], [*Variant*], [*$Delta$CPI*], [*Median*], [*68% band*], [*$P_(1\/2)$*],
      [*$Delta$FR007*], [*$Delta$GDP*], [*$max |tilde(nu)| \/ sigma$*],
    ),
    table.hline(stroke: 0.5pt),
    [Full], [Penalty], [+0.03], [+0.06], [#box[\[−0.02, +0.24\]]], [0.02], [+0.13], [−0.17], [1.0],
    [Full], [Narr. only], [+0.01], [–], [–], [–], [+0.16], [−0.24], [1.7],
    [Full], [HFI only], [+0.04], [–], [–], [–], [+0.13], [−0.16], [1.6],
    [CPI + GDP], [Penalty], [+0.07], [+0.13], [#box[\[−0.09, +0.63\]]], [0.19], [+0.42], [−0.58], [2.9],
    [CPI + GDP], [Narr. only], [+0.02], [–], [–], [–], [+0.59], [−0.88], [6.3],
    [CPI + GDP], [HFI only], [+0.15], [–], [–], [–], [+0.50], [−0.63], [6.3],
    [CPI only], [Penalty], [+0.03], [+0.20], [#box[\[+0.04, +0.54\]]], [0.16], [+0.12], [−0.15], [1.2],
    [CPI only], [Narr. only], [+0.01], [–], [–], [–], [+0.17], [−0.26], [1.8],
    [CPI only], [HFI only], [+0.09], [–], [–], [–], [+0.29], [−0.36], [3.7],
    [Full], [$lambda_pi = 2$], [+0.08], [+0.17], [#box[\[+0.02, +0.45\]]], [0.09], [+0.09], [−0.07], [3.6],
    [Full], [#box[2015–22 IRFs]], [−0.03], [0.00], [#box[\[−0.08, +0.11\]]], [0.01], [−0.09], [−0.15], [1.2],
    [CPI + GDP], [#box[2015–22 IRFs]], [−0.14], [+0.05], [#box[\[−0.11, +0.37\]]], [0.08], [−0.35], [−0.73], [3.2],
    [CPI only], [#box[2015–22 IRFs]], [+1.06], [+0.45], [#box[\[+0.13, +0.85\]]], [0.42], [+0.70], [+4.62], [23.9],
    [Full], [Wide], [+0.16], [+0.16], [#box[\[+0.03, +0.40\]]], [0.04], [−0.13], [+0.48], [6.6],
    [Full], [#box[Wide, no puzzle]], [+0.05], [+0.05], [#box[\[0.00, +0.16\]]], [0.00], [−0.12], [+0.41], [5.5],
    [CPI + GDP], [Wide], [+0.27], [+0.41], [#box[\[+0.11, +0.79\]]], [0.26], [+0.13], [+0.36], [9.5],
    [CPI + GDP], [#box[Wide, no puzzle]], [+0.02], [+0.13], [#box[\[0.00, +0.36\]]], [0.00], [0.00], [+0.39], [7.2],
    [CPI only], [Wide], [+0.81], [+0.81], [#box[\[+0.33, +1.16\]]], [0.62], [−0.22], [+1.91], [30.8],
    [CPI only], [#box[Wide, no puzzle]], [+0.20], [+0.36], [#box[\[+0.16, +0.52\]]], [0.00], [+0.15], [+5.05], [97.5],
    table.hline(),
  ),
  caption: [Robustness of the policy-induced effects, 2023–2025 averages (pp), 2002–2022 BVAR baseline. Columns as in @tab:cf-summary; posterior bands are reported only where computed. *Penalty*: adds the shock-size penalty with $lambda_nu = 1$. *Narr. only* / *HFI only*: a single identification scheme. *2015–22 IRFs*: narrative and HFI IRFs re-estimated on 2015–2022, with the baseline unchanged. *Wide*: one COVID dummy per month from January 2020 to June 2021 in both the baseline BVAR and the IRF VARs. This changes the baseline itself, so the CPI gap becomes 1.31pp. Rules: *Full* = CPI + GDP + REER; *CPI + GDP*; *CPI only* (@sec:loss).],
)<tab:cf-robustness>]
}
