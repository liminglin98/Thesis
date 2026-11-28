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
    [Full], [$lambda_nu = 0$], [−0.10], [–], [–], [–], [+0.58], [−0.84], [3.7],
    [Full], [Narr. only], [+0.07], [–], [–], [–], [+0.33], [−0.34], [0.7],
    [Full], [HFI only], [+0.10], [–], [–], [–], [+0.22], [−0.17], [1.1],
    [CPI + GDP], [$lambda_nu = 0$], [+0.88], [–], [–], [–], [+1.41], [−0.90], [3.4],
    [CPI + GDP], [Narr. only], [+0.22], [–], [–], [–], [+1.01], [−1.00], [0.9],
    [CPI + GDP], [HFI only], [+0.53], [–], [–], [–], [+1.06], [−0.72], [1.8],
    [CPI only], [$lambda_nu = 0$], [+1.09], [–], [–], [–], [−0.62], [+1.93], [12.5],
    [CPI only], [Narr. only], [+0.31], [–], [–], [–], [+1.21], [−1.11], [0.6],
    [CPI only], [HFI only], [+0.73], [–], [–], [–], [+1.38], [−0.81], [0.9],
    [Full], [$lambda_pi = 2$], [+0.02], [+0.26], [#box[\[+0.03, +0.59\]]], [0.19], [+0.46], [−0.56], [1.1],
    [Full], [#box[2015–22 IRFs]], [−0.13], [+0.12], [#box[\[−0.13, +0.60\]]], [0.19], [−0.09], [−0.84], [0.7],
    [CPI + GDP], [#box[2015–22 IRFs]], [−0.06], [+0.72], [#box[\[+0.30, +0.95\]]], [0.67], [−0.48], [−0.82], [0.7],
    [CPI only], [#box[2015–22 IRFs]], [+0.59], [+0.99], [#box[\[+0.80, +1.06\]]], [0.96], [+0.46], [+2.49], [1.1],
    [Full], [Wide], [+0.11], [+0.22], [#box[\[+0.08, +0.60\]]], [0.14], [−0.01], [+0.24], [1.2],
    [Full], [#box[Wide, no puzzle]], [+0.04], [+0.07], [#box[\[0.00, +0.24\]]], [0.00], [−0.01], [+0.12], [1.2],
    [CPI + GDP], [Wide], [+0.83], [+0.77], [#box[\[+0.30, +1.10\]]], [0.60], [+1.17], [+0.26], [1.6],
    [CPI + GDP], [#box[Wide, no puzzle]], [0.00], [+0.16], [#box[\[+0.02, +0.38\]]], [0.00], [+0.34], [+0.19], [1.1],
    [CPI only], [Wide], [+0.96], [+0.99], [#box[\[+0.54, +1.17\]]], [0.78], [+1.76], [−0.14], [1.0],
    [CPI only], [#box[Wide, no puzzle]], [+0.14], [+0.31], [#box[\[+0.10, +0.47\]]], [0.00], [−0.75], [+0.45], [0.5],
    table.hline(),
  ),
  caption: [Robustness of the policy-induced effects, 2023–2025 averages (pp), 2002–2022 BVAR baseline. Columns as in @tab:cf-summary; posterior bands are reported only where computed. $lambda_nu = 0$: no shock-size penalty. *Narr. only* / *HFI only*: a single identification scheme. *2015–22 IRFs*: narrative and HFI IRFs re-estimated on 2015–2022, with the baseline and shock-penalty scale unchanged. *Wide*: one COVID dummy per month from January 2020 to June 2021 in both the baseline BVAR and the IRF VARs. This changes the baseline itself, so the CPI gap becomes 1.31pp. Rules: *Full* = CPI + GDP + REER; *CPI + GDP*; *CPI only* (@sec:loss).],
)<tab:cf-robustness>]
}
