// Rule-Based Monetary Policy in China: An Empirics-Only Counterfactual Analysis
// Converted from Lin_Research Proposal.tex

#set document(
  title: "Rule-Based Monetary Policy in China: An Empirics-Only Counterfactual Analysis",
  author: "Liming Lin",
)

#set page(
  paper: "a4",
  margin: 1in,
)

#set text(
  font: "New Computer Modern",
  size: 12pt,
  lang: "en",
)

#set par(
  justify: true,
  leading: 0.85em, // approximates one-half spacing
  first-line-indent: 1.5em,
)
#set page(
  footer: context [
    #align(center)[
      #counter(page).display()
    ]
  ]
)
#show heading: set block(

  above: 1.5em,

  below: 1em,

)

#set heading(numbering: "1.1")

// Formal cover page
#set page(footer: none)
#align(center)[
  #v(3em)
  #text(size: 18pt, weight: "bold")[
    Rule-Based Monetary Policy in China: \
    An Empirics-Only Counterfactual Analysis
  ]

  #v(4em)
  #text(size: 14pt, weight: "bold")[Liming Lin]

  #v(4em)
  #text(weight: "bold")[Supervisor]
  #v(0.5em)
  Paul Bouscasse

  #v(2em)
  #text(weight: "bold")[Jury Members]
  #v(0.5em)
  Paul Bouscasse \
  Axelle Ferrière

  #v(4em)
  May 2026
]

#pagebreak()
#counter(page).update(1)
#set page(
  footer: context [
    #align(center)[
      #counter(page).display()
    ]
  ]
)

// Title page
#align(center)[
  #v(1em)
  #text(size: 16pt, weight: "bold")[
    Rule-Based Monetary Policy in China: \
    An Empirics-Only Counterfactual Analysis
  ]

  #v(1em)
  #text(size: 12pt)[
    Liming Lin#footnote[Sciences Po Paris. Supervisor: Paul Bouscasse. Jury: Paul Bouscasse, Axelle Ferrière. I am also grateful to Jeanne Commault and to faculty and students at the Department of Economics for their helpful comments. I thank an anonymous friend for facilitating access to a commercial data terminal. All errors are my own.]
  ]

  #v(0.5em)
  May 2026

  #v(0.5em)
  #link("https://github.com/liminglin98/Thesis/blob/main/Rule-Based%20Monetary%20Policy%20in%20China.pdf")[\[Click here for latest version\]]
]

#v(2em)

// Abstract
#align(center)[
  #text(weight: "bold")[Abstract]
]

#block(inset: (left: 0.5in, right: 0.5in))[
  #set par(first-line-indent: 0em)
  Since 2023, Chinese CPI inflation has hovered near zero, persistently undershooting the targets set in the annual Government Work Report (GWR). This paper applies the sufficient-statistics approach of McKay and Wolf (2023) and Caravello, McKay and Wolf (2026) to measure how much of that shortfall interest-rate policy could have closed had the People's Bank of China followed an explicit targeting rule over 2023--2025. Two sets of impulse responses to shocks to the 7-day interbank repo fixing rate (FR007), one identified from a narrative policy-rule residual and one from high-frequency surprises on policy announcement dates, are combined with a Bayesian VAR baseline projection. The two shocks, both dated January 2023, are chosen to approximate alternative targeting rules as closely as possible. Under a rule that reflects the PBoC's multiple objectives (inflation, output, and exchange-rate stability), rate policy would have raised average CPI by about 0.1pp (posterior median; 68% band −0.01 to +0.34pp), against a 1.1pp gap between the target and the baseline forecast. The posterior probability of closing even half of that gap is about 5%. Narrower rules deliver larger gains only with policy shocks far outside historical experience, either a sharp tightening that exploits a short-run positive response of CPI or large offsetting shocks. With this price puzzle removed, no rule closes half of the gap, even at the 95th percentile of the posterior.

  #v(0.5em)
  *Keywords:* monetary policy, counterfactuals, China, inflation targeting, sufficient statistics. \
  *JEL codes:* E52, E58, E31.
]

#v(2em)

= Introduction

Since 2023, Chinese CPI inflation has hovered near zero, persistently undershooting the official targets set in the annual Government Work Report (GWR). The GWR CPI targets for 2023, 2024, and 2025 were 3%, 3%, and roughly 2%, respectively; realized year-on-year CPI growth over the same period averaged close to zero. Producer prices have remained in negative territory since late 2022, and the deflationary stance has coincided with severe liquidity stress in the real estate sector, exemplified by the bankruptcies and near-defaults of major developers such as Evergrande and Country Garden, and with elevated local government financing-vehicle (LGFV) debt risks. The episode also differs from earlier easing cycles: whereas the PBoC paired deep benchmark-rate and reserve-requirement cuts with large-scale stabilization efforts in 2008--09 and 2015--16, the post-2022 response was slower and more incremental, despite a comparably visible deterioration in price dynamics.

Despite these pressures, the People's Bank of China (PBoC) has maintained a cautious, gradualist stance. The 1-year Loan Prime Rate (LPR), now the principal anchor for new loan pricing, has been lowered only moderately, from 3.65% in 2022 to roughly 3.0% in early 2026, a pace that has been widely viewed as insufficient to arrest the deflationary spiral.#footnote[See, for example, the discussion of monetary policy options in the IMF's Article IV consultations with China for 2024 and 2025 @IMFChina2024 @IMFChina2025.] In recent years, the Central Economic Work Conference (CEWC) has introduced the formulation of "a reasonable rebound in the price level" (_wujia heli huisheng_, 物价合理回升); the 2025 CEWC explicitly tied this objective to the conduct of monetary policy. These developments raise a quantitative question about the recent past: how much of the inflation-target miss could interest-rate policy have closed? Equivalently, what would the trajectory of Chinese CPI, output, and the exchange rate have looked like over 2023--2025 if the PBoC had followed an explicit, rule-based targeting policy?

*Approach.* This paper answers that question by applying to China the sufficient-statistics approach of #cite(<McKayWolf2023>, form: "prose"), as implemented with empirical impulse responses by #cite(<CaravelloEtAl2026>, form: "prose").#footnote[Throughout the paper we refer to @CaravelloEtAl2026 as "CMW2026" and to the foundational result in @McKayWolf2023 as "MW2023".] The approach builds on the sufficient-statistics insight of #cite(<McKayWolf2023>, form: "prose"): under weak structural assumptions, evaluating macroeconomic outcomes under alternative monetary policy rules requires only two empirically estimable objects, a reduced-form baseline projection of the economy and the causal impulse-response functions (IRFs) of macro variables to monetary policy shocks. The causal effects needed are those of policy shocks, both contemporaneous and anticipated, as of the forecast date. A finite set of empirically identified shocks covers only part of that space, so an alternative rule can be approximated rather than implemented exactly. CMW2026 use structural models to fill in the rest; the version applied here uses only the empirical responses, without a fully specified structural model. The framework is therefore well-suited to settings where the underlying structure is poorly known, arguably the case for China, where the political and economic structures complicate any DSGE-style identification of mechanisms.

The empirical implementation proceeds in four blocks, in the spirit of the CMW2026 applications to U.S. data. First, a 7-variable Bayesian VAR with Minnesota prior, estimated on monthly data from 2002 onward, produces a baseline projection of the Chinese economy from a chosen forecast date. Second, narrative monetary policy shocks are identified as the residual of a forward-looking policy rule for FR007 that combines elements from #cite(<ChenXiaoZha2025>, form: "prose") (asymmetric output gap, lagged interest rate) and #cite(<MirandaAgrippinoNenovaRey2026>, form: "prose") (post-2006 exchange-rate gap term). Third, high-frequency shocks are constructed as daily close-to-close FR007 changes on dates of PBoC announcements that involve a change in one of the core policy instruments (7-day reverse repo, 1-year MLF, 1-year LPR, RRR for large financial institutions, and pre-2015 benchmark deposit/lending rates) and aggregated to monthly frequency. Fourth, the sizes of one narrative and one HFI shock, both dated at the forecast date of January 2023, are chosen to minimize a weighted quadratic loss. The two impulse responses enter as the two columns of the policy-shock causal-effect matrix. The loss covers CPI deviations from the GWR target, output deviations from the GWR growth target, FR007 first differences (a smoothness penalty), and policy-induced deviations of the real effective exchange rate from its baseline path. It is evaluated over the 2023--2025 window plus twelve further months. We report the result as the policy-induced effect, the counterfactual minus the baseline, and compare it with the gap between the GWR target and the baseline forecast.

*Findings.* Three results emerge.

First, under the full specification, which weights CPI, output, and exchange-rate objectives as a stand-in for the PBoC's multi-objective mandate, rate policy leaves CPI essentially unchanged. The policy-induced effect on average 2023--2025 CPI is +0.04pp at the point estimate and +0.10pp at the posterior median (68% band −0.01 to +0.34pp), against a 1.1pp gap between the GWR target and the baseline forecast. The posterior probability of closing even half of that gap is 0.05. A further 1.4pp gap between the baseline forecast and realized CPI lies outside the reach of the counterfactual by construction, so the shortfall measured against realized inflation is larger still.

Second, rules that drop the output or exchange-rate objectives raise CPI by more, but only with policy shocks far outside historical experience. Under CPI + GDP targeting the effect is +0.13pp (median +0.29pp) and requires a 2.6pp jump in FR007 in January 2023. Under CPI-only targeting it is +0.52pp (median +0.68pp) and requires narrative and HFI shocks of opposite sign, each more than 20 standard deviations. Both FR007-based identification schemes deliver an initial _positive_ CPI response to a contractionary shock, a price puzzle. Following #cite(<MirandaAgrippinoNenovaRey2026>, form: "prose"), the puzzle plausibly reflects the large weight of housing-related costs (rents and owner-occupied equivalent) in the residence component (居住类) of the Chinese CPI. With the short-run positive CPI response set to zero, no rule closes half of the gap, even at the 95th percentile of the posterior.

Third, the full specification does not ease. It raises FR007 by about 0.6pp relative to the baseline in January 2023, an effect that fades over the following two years, because the baseline forecasts GDP growth about 1pp above the 5% target. Realized growth came in near target and realized CPI far below it, so the difference between the counterfactual and realized rate paths should not be read as evidence that realized policy was too loose. With a wider window of COVID dummies, the baseline GDP forecast falls close to realized growth, the tightening disappears, and the CPI effect remains small.

*Contributions.* This paper makes three contributions.

_First_, it is, to our knowledge, the first application of the sufficient-statistics counterfactual approach of #cite(<McKayWolf2023>, form: "prose") and #cite(<CaravelloEtAl2026>, form: "prose") to China. The application is non-trivial: the approach is usually applied around the federal funds rate as a single, well-identified policy instrument, while the PBoC operates a multi-instrument framework with dual-track rates. The paper takes a clear stand on this issue by selecting FR007, the market repo rate that anchors HFI surprises and is closely related to the R007 rate that #cite(<ChenXiaoZha2025>, form: "prose") use as the dependent variable in their policy rule, as the unifying instrument across all four building blocks.

_Second_, the paper combines two distinct shock-identification schemes within a single counterfactual exercise. As in CMW2026, two identified shocks enter as columns of the causal-effect matrix, here a narrative and an HFI shock to FR007, so the solver can combine them rather than privileging one empirical representation ex ante. This is more demanding than the standard practice in the China monetary-policy literature, where a single shock series is typically estimated and compared across alternatives. Combining the two also creates a pitfall: when a rule asks for more than the two responses can deliver, the optimizer can pair large shocks of opposite sign and use the difference between them. The paper reports the size of the recovered shocks relative to their historical volatility, and a variant that penalizes it.

_Third_, the paper proposes two diagnostics that make the counterfactual robust to the price puzzle, a common feature of rate-based identification in emerging markets. The first is a sign-restricted (ease-only) solution, solved as a quadratic program. The second is a bound that removes the short-run positive CPI response. Both are simple to implement and show how much of a counterfactual gain rests on the puzzle. A counterfactual based on the CMPI of MANR, which aggregates the full instrument toolkit and shows a shorter price puzzle, serves as an additional diagnostic.

*Roadmap.* @sec:context provides institutional background on the PBoC's policy framework and on the Government Work Report target system. @sec:literature reviews the related literature on monetary policy identification and counterfactual policy evaluation. @sec:strategy sets out the empirical framework, including the BVAR baseline projection, the two shock-identification schemes, the joint counterfactual solver, and the price-puzzle diagnostics. @sec:data describes the data. @sec:irf presents the estimated impulse responses and discusses the price puzzle. @sec:counterfactual reports the main counterfactual results. @sec:discussion discusses limitations and avenues for future research. @sec:conclusion concludes.

= Chinese Context <sec:context>
== PBoC: From Subordinate Agency to Independent Institution

The PBoC acquired formal central-bank status in 1983 and legal separation from the Ministry of Finance in 1995, after an earlier period in which monetary policy was subordinated to fiscal priorities @ZhengWang2021 @BellFeng2014. Subsequent reforms strengthened its operational capacity: the 1998 branch reform reduced local-government influence, and the separation of supervisory functions in the 2000s allowed the central bank to focus more narrowly on monetary policy and financial stability.

Formal autonomy, however, has never implied full policy independence. Monetary policy authority ultimately remains with the State Council, and the Monetary Policy Committee serves only an advisory role. As #cite(<MirandaAgrippinoNenovaRey2026>, form: "prose") note, substantive policy decisions require State Council approval, limiting the timeliness and forward-looking character of PBoC communication. This institutional setting is the relevant backdrop for the counterfactual exercise: the paper quantifies the implications of a shift toward rule-based targeting, not what the PBoC could have achieved unilaterally within the existing political structure.

== Evolution of Monetary Policy Tools

The transformation of PBoC's policy toolkit over the past three decades reflects both its institutional evolution and a set of structural features specific to China's financial system. In the earlier part of the sample, PBoC relied primarily on quantity-based instruments, especially the Reserve Requirement Ratio (RRR), administratively set benchmark lending and deposit rates, and direct guidance over M2 and total credit growth. The preference for these tools was not simply inertia or imitation of an older Fed playbook; it reflected practical constraints on price-based transmission. China's interest rate markets were heavily repressed for much of this period, with binding ceilings on deposit rates and floors on lending rates that limited the scope for market interest rates to serve as effective policy signals. In an environment where bank lending was allocated partly by administrative guidance and partly through state-owned banks with soft budget constraints, controlling the quantity of credit was a more reliable lever than adjusting its price @DasSong2023. PBoC's mandate compounded this: unlike central banks with a single inflation target, PBoC operated under multiple official objectives, including price stability, economic growth, employment, exchange rate stability, and financial market development, which favored a toolkit broad enough to address each dimension separately @MirandaAgrippinoNenovaRey2026. M2 growth served as the primary intermediate target through the mid-2010s, with the RRR functioning as a blunt but effective instrument for managing aggregate bank liquidity. From 2012, as the rise of shadow banking eroded the correspondence between M2 and broader credit conditions, PBoC increasingly emphasized Total Social Financing (TSF), which better captured off-balance-sheet and non-bank lending @ChenRenZha2018. During the WTO-era surplus years, Central Bank Bills were added as a sterilization instrument to absorb the excess liquidity generated by foreign exchange inflows, and were phased out after 2013 as the exchange rate regime was liberalized and the sterilization motive diminished.

The transition toward price-based policy accelerated from 2013 onward, alongside a recognition by PBoC itself that the correlation between M2 and real activity was weakening as the economy became more market-oriented @YiGang2018PressConference; this transition was later reinforced by the broader financial liberalization agenda of the 13th Five-Year Plan. PBoC introduced the Standing Lending Facility (SLF) and the Medium-Term Lending Facility (MLF) to manage short- and medium-term liquidity respectively, with the SLF rate forming the corridor ceiling. The completion of deposit rate liberalization in October 2015 and the progressive elevation of the PBoC's 7-day reverse repo rate (its open-market-operation policy rate) as the operational short-term anchor, tracked closely by market rates such as the 7-day interbank repo fixing rate (FR007), marked the emergence of a two-tier interest rate corridor. The reform of the Loan Prime Rate (LPR) in August 2019, reconstituting it as a spread over the 1-year MLF rate, extended price-based transmission into the retail credit market. By the latter part of the sample, the composite monetary policy indicator (CMPI) of #cite(<MirandaAgrippinoNenovaRey2026>, form: "prose") co-moves primarily with FR007, the 3-month SHIBOR, and the LPR, while RRR adjustments continue as a supplementary structural liquidity tool. #cite(<ChenXiaoZha2025>, form: "prose") build their policy rule around the 7-day interbank repo rate R007, and #cite(<DasSong2023>, form: "prose") build their shock identification around FR007 Interest Rate Swap movements, reflecting the status of the 7-day interbank repo rate as the primary observable market policy rate in the post-2015 framework.

Despite the move toward price-based tools, China remains a multi-instrument system. Structural facilities such as the Pledged Supplementary Lending program, re-lending, and re-discounting increasingly direct subsidized liquidity toward preferred sectors, blurring the boundary between monetary and fiscal policy and complicating the interpretation of any single observable policy indicator. Those identification issues return below; for the present paper, the key implication is that FR007 must be treated as a summary of the short-rate stance rather than as the whole policy regime.

== The Government Work Report Target System

The Government Work Report (GWR), delivered by the Premier to the National People's Congress each March, sets annual numerical objectives for GDP growth, CPI inflation, employment, and the fiscal deficit. These are not legally binding commitments: the PBoC's statutory mandate contains no quantitative CPI target. The GWR targets instead function as an implicit accountability device, providing a public benchmark for evaluating policy priorities. The counterfactual therefore asks not what would have happened under a legally embedded inflation-targeting regime, but what would have happened had the PBoC treated the government's own announced objectives as binding operational constraints.

The Central Economic Work Conference (CEWC), convened each December, sets the agenda that the subsequent GWR operationalizes. Its recent language on a "reasonable rebound in the price level" and on monetary support for that objective helps justify treating the announced CPI benchmark as economically meaningful rather than purely rhetorical. The 2025 GWR lowered the CPI target from "around 3%" to "around 2%," retained in 2026; the loss function takes the stated target as the operative benchmark.

#figure(
  image("outputs/figures/quarterly_real_gdp_growth_vs_target.png", width: 92%),
  caption: [Official quarterly real GDP growth and the Government Work Report GDP target, 2002–2025.],
) <fig:gdp-target-comparison>

One further reason to use the GWR benchmarks rather than a conventional Taylor rule is that both the inflation and growth targets are observable. The loss function can therefore be built from public targets rather than from estimates of unobservable potential output or the natural rate of interest. In that sense, the exercise is closer to evaluating an announced nominal-income-style benchmark than to estimating a conventional Taylor rule.

#figure(
  image("outputs/figures/monthly_cpi_vs_target.png", width: 92%),
  caption: [Monthly CPI inflation and the Government Work Report CPI target, 2002-2025.],
) <fig:cpi-target-comparison>

= Literature Review on Macroeconomic Policy Counterfactuals <sec:literature>

Evaluating the macroeconomic effects of monetary policy faces two interlocking problems. First, policy responds endogenously to the state of the economy, so the observed correlation between policy variables and macroeconomic outcomes cannot be interpreted causally without identifying restrictions. Second, even if the causal effects of unanticipated policy actions can be identified, the relationships between policy and outcomes are not generally invariant to changes in the systematic component of policy, which is the #cite(<Lucas1976>, form: "prose") critique. A counterfactual exercise is meaningful only insofar as the relationships used to construct it remain valid under the contemplated change in the policy rule.

Two parallel literatures have responded to these problems. The first, organized around vector autoregressions (VARs), seeks to identify policy shocks while remaining as agnostic as possible about deep structural parameters. The second, organized around the New Keynesian (NK) research program, builds fully specified microfounded models in which the structural parameters are by construction invariant to the policy rule. A recent third line of work bridges these approaches by establishing sufficient-statistics conditions under which counterfactuals can be obtained from reduced-form objects alone. This paper sits within the third tradition and applies its empirics-only variant to China.

== The reduced-form VAR tradition

The modern empirical literature on monetary policy traces to #cite(<Sims1980>, form: "prose"), who proposed VARs as an alternative to the large-scale structural macroeconometric models that had dominated the field, on the grounds that their identifying restrictions were "incredible." Within this tradition, a substantial sub-literature has developed methods to identify exogenous variation in policy. Two principal approaches have emerged. Narrative methods, originating in #cite(<RomerRomer2004>, form: "prose"), residualize policy decisions against the systematic policy rule by exploiting documentary evidence on policy intentions; high-frequency identification (HFI) methods, originating in #cite(<Kuttner2001>, form: "prose") and extended in #cite(<GSS2005>, form: "prose") and #cite(<NakamuraSteinsson2018>, form: "prose"), exploit movements in market rates within tight windows around policy announcements. The identified shock series are typically used as external instruments in SVAR settings @MertensRavn2013 @StockWatson2018 to recover impulse response functions.

Both shock-identification approaches face ongoing challenges. The most prominent is the information-effect critique: that even properly identified policy shocks may convey private central-bank information about future economic conditions, so the responses of macro variables to "shocks" reflect both the direct policy impulse and an information channel @NakamuraSteinsson2018 @JarocinskiKaradi2020. Recent work pushes back on this interpretation, arguing that what appears as an information effect is largely a response to predictable economic news @MirandaAgrippino2021 @BauerSwanson2023. Because both methods are central to the methodology of this paper, @sec:strategy returns to them in greater detail and surveys the literature on their application to China.

Once policy shocks are identified, the natural next step in the VAR tradition is to construct counterfactual paths by manipulating the shock sequence in an estimated SVAR. #cite(<BGW1997>, form: "prose") implement this approach for oil-price shocks, asking how much of the post-shock decline in U.S. output is attributable to the systematic monetary response rather than to oil prices directly. #cite(<SimsZha1995>, form: "prose") develop the canonical multi-variable identified VAR and use it to evaluate alternative U.S. policy regimes. The principal difficulty with this strategy is that VAR-based counterfactuals constructed by repeatedly drawing policy shocks to implement an alternative rule remain vulnerable to the Lucas critique. If private agents had expected the alternative rule to prevail, the reduced-form coefficients of the VAR, including the relationship between shocks and outcomes, would generally differ. Reduced-form counterfactuals are thus best understood as informative about modest deviations from the prevailing rule, rather than as evaluations of large or persistent regime changes.

== The structural NK tradition

The parallel response to the Lucas critique builds models in which agents optimize given the policy rule, so that the parameters describing preferences and frictions are invariant by construction. Medium-scale New Keynesian DSGE models became the workhorse for monetary-policy counterfactuals, while later HANK work showed that transmission can change materially once household heterogeneity and incomplete markets are modeled explicitly @CEE2005 @SmetsWouters2007 @KMV2018 @AuclertEtAl2021. The strength of the structural approach is regime invariance; its cost is model dependence, since different assumptions about frictions and heterogeneity can imply different counterfactual answers.

== Sufficient statistics and the empirics-only revival

A recent line of work bridges these two traditions. #cite(<McKayWolf2023>, form: "prose") establish that, under invertibility, the impulse responses of macroeconomic variables to a set of contemporaneous and anticipated ("news") shocks to the prevailing policy rule, together with a baseline projection of the economy, constitute a sufficient statistic for counterfactual policy evaluation under a wide class of alternative rules. The key idea is that the counterfactual is constructed not by changing the policy rule and re-propagating through the estimated reduced-form dynamics, the strategy of #cite(<SimsZha1995>, form: "prose"), which encounters the Lucas critique because the reduced-form dynamics themselves depend on the prevailing rule, but by implementing the alternative policy path through a sequence of policy and news shocks, all occurring within the prevailing rule. Under linearity, this within-regime construction is mathematically equivalent to the across-regime counterfactual to first order, and the estimated responses already encode the private-sector reaction to such shocks. All the shocks used for the counterfactual are dated at the same forecast date, so agents respond once to the whole implied policy path. The validity of this equivalence depends on the contemplated counterfactual remaining within the span of historically observed policy movements; the scope of this assumption is discussed in @sec:assumptions. In practice only a few policy shocks can be identified, so McKay and Wolf form the best approximation to the alternative rule from those available. #cite(<CaravelloEtAl2026>, form: "prose") use structural models, disciplined by the empirical responses, to extrapolate to the full set of policy paths, and compare the results with those from the empirical responses alone. #cite(<BouscasseHong2024>, form: "prose") apply a closely related sufficient-statistics framework to evaluate counterfactual fiscal rules in the United States.

The sufficient-statistics literature thus offers an alternative to both horns of the structural-vs-reduced-form trade-off: it retains the empirical discipline of the VAR tradition while reducing the need to commit to a full structural model. Its empirical demands remain substantial, however, because reliable policy IRFs are still required in settings where instruments are multiple and expectations are difficult to observe.

== Position of this paper

This paper applies the sufficient-statistics approach with empirical impulse responses to evaluate counterfactual Chinese monetary policy over the 2023-2025 deflationary episode. The exercise serves two purposes. First, it stress-tests the framework outside its original U.S. context, in a setting where policy is conducted through a multi-instrument operating framework, where fiscal-monetary coordination is institutionalized, and where the structural transmission of policy is incompletely understood, which are conditions that arguably make the empirics-only approach more attractive than the structural alternative, but that also raise concerns about whether its identification requirements can be met. Second, it quantifies how much of the gap between inflation and the announced Government Work Report targets a rule-based PBoC could have closed with interest-rate policy, and how much of any counterfactual gain rests on the short-run price puzzle in the estimated transmission.

The identification of Chinese monetary policy shocks, which feed the framework, draws on a parallel literature that has adapted both narrative and high-frequency methods to the Chinese institutional setting. That literature covering work by #cite(<ChenRenZha2018>, form: "prose"); #cite(<ChenXiaoZha2025>, form: "prose"); #cite(<MirandaAgrippinoNenovaRey2026>, form: "prose"); #cite(<DasSong2023>, form: "prose"); #cite(<HeEtAl2023>, form: "prose"); and #cite(<GurkaynakIpekRicco2026>, form: "prose"), among others is reviewed in @sec:strategy alongside the implementation details of the methodology.

= Empirical Strategy <sec:strategy>

== The CMW Sufficient-Statistics Approach

The sufficient-statistics approach of #cite(<McKayWolf2023>, form: "prose") and #cite(<CaravelloEtAl2026>, form: "prose") (henceforth CMW) requires two empirical objects: a baseline projection and policy IRFs. Operationally, the counterfactual path is the baseline forecast plus a transmission map applied to a set of policy shocks, dated at the forecast date, chosen to satisfy an alternative rule as closely as possible. The interpretation remains within-regime: the IRFs are held fixed, so the contemplated policy deviation must stay within the span of historically observed policy movements rather than represent a wholesale regime change.

=== Core Equations

CMW formalize the sufficient-statistics result with two objects. First, under the prevailing policy regime, the observed vector of macroeconomic variables admits the Wold representation

$ y_t = sum_(ell = 0)^infinity Psi_ell u_(t - ell), $

where $u_t$ denotes orthogonalized one-step-ahead forecast errors. Second, allowing arbitrary wedges $nu$ in the policy rule defines the policy-transmission map

$ y = Theta_nu nu, $

where $Theta_nu$ collects the paths of macroeconomic outcomes implementable through policy shocks at all horizons. Proposition 1 of CMW (2026) shows that, if the underlying SVMA process is invertible, then knowledge of $Theta_nu$ together with the Wold representation is sufficient to recover the counterfactual process under an alternative monetary-policy rule and its implied second moments; their discussion in §2.2 clarifies that invertibility matters here because it ensures that the Wold representation delivers the relevant forecasts. For the purposes of this paper, the implication is simple: once baseline forecasts and policy causal effects are known, the counterfactual can be constructed without fully specifying the rest of the economy.

=== Assumptions and Their Validity in the Chinese Context <sec:assumptions>

The CMW framework rests on several maintained assumptions, each of which is non-trivial in China.

*Fiscal environment.* The framework assumes a fixed fiscal rule and a unified fiscal authority. China violates both conditions: fiscal institutions changed materially over the sample, and local governments account for a large share of spending while monetary-fiscal coordination is organized through the State Council. Estimated IRFs may therefore absorb correlated fiscal responses rather than monetary transmission alone.

*No information effects.* Monetary shocks should reflect policy transmission rather than private information about fundamentals. Whether PBoC actions contain such information effects remains open; the issue is revisited in @sec:info-effects.

*Symmetric effects.* The framework assumes that expansionary and contractionary shocks have mirror-image responses. The sign-split exercises in the appendix support this for narrative shocks: easing lowers CPI in the short run by about as much as tightening raises it, so the price puzzle appears in both directions. The CMPI split is also broadly symmetric. The HFI split is much less precise: after HFI easing shocks, the short-run CPI response is close to zero rather than a mirror image of the puzzle, although the bands are wide. If easing does not produce the short-run CPI decline implied by symmetry, the price-puzzle-removed bound of @sec:puzzle-diagnostics is the more relevant benchmark for an easing counterfactual.

*Single policy instrument.* The main specification treats FR007 as a sufficient summary of the short-rate stance in a multi-instrument framework. The counterfactual should therefore be read as asking what would have happened under a different interbank-rate path, not as identifying the effects of each PBoC instrument separately. CMPI-based results provide a diagnostic in @sec:cmpi-cf.

*Within-regime shocks.* The counterfactual is credible only if the recovered policy shocks stay close to the range of historically observed policy surprises. The size of each shock is therefore reported relative to the standard deviation of that identified shock (@tab:cf-summary). Under the full specification the largest is 1.8 standard deviations. Under CPI + GDP targeting it is 5.6 and under CPI-only targeting 25, so those two rules are not credible as specified; @sec:penalty reports a variant that penalizes shock size.


== Narrative Shock Identification <sec:narrative>

=== Genealogy

The #cite(<RomerRomer2004>, form: "prose") approach, regressing the policy rate on the central bank's own forecasts and extracting residuals, does not translate directly to China for two reasons: the PBoC does not publish macroeconomic forecasts comparable to the Fed's Greenbook, and there exist no authoritative estimates of potential output or the natural rate of interest for China. The Government Work Report (GWR) targets serve as a pragmatic substitute for these unobservable benchmarks.

Several papers have adapted the narrative approach to the Chinese context. @tab:narrative-genealogy summarizes the key methodological choices across specifications.

#figure(
  table(
    columns: 4,
    align: (left, left, left, left),
    table.header(
      [],
      [Chen, Xiao & Zha (2025)],
      [Miranda-Agrippino et al. (2026)],
      [This paper],
    ),
    [*LHS variable*], [R007 (quarterly)], [CMPI], [FR007],
    [*RHS timing*], [Contemporaneous], [Lagged ($t - 1$)], [Lagged ($t - 1$)],
    [*Exchange rate gap*], [No], [Yes (CPR × spot-parity gap)], [Yes],
    [*Asymmetric GDP response*], [Yes (threshold from CRZ 2018)], [Yes (threshold ≈ 1pp)], [Yes (threshold ≈ 1pp)],
    [*Sample*], [2001Q1–2018Q4], [2002–2019], [2002–2022],
  ),
  caption: [Narrative policy-rule specifications for China.],
) <tab:narrative-genealogy>

#cite(<ChenRenZha2018>, form: "prose") (henceforth CRZ) estimated a monetary policy rule for China with M2 growth as the dependent variable, with an important innovation: an asymmetric, regime-switching response to the GDP gap, reflecting the PBoC's greater tolerance for above-target growth than below-target growth. #cite(<ChenXiaoZha2025>, form: "prose") (henceforth CXZ) carry this rule over to an interest-rate setting, estimating it at quarterly frequency (2001Q1–2018Q4) on the 7-day interbank repo rate R007. They use the market rate as a proxy for the PBoC's 7-day reverse repo rate, whose series is available only from 2012.

#cite(<MirandaAgrippinoNenovaRey2026>, form: "prose") (henceforth MANR) introduced the Composite Monetary Policy Indicator (CMPI) on the left-hand side of the regression, which aggregates the PBoC's instruments with time-varying equal weights (13 instrument categories in MANR's Table A.1; 37 monthly series in our reconstruction, @app:cmpi-reconstruction). They further added an exchange rate gap term and used lagged ($t - 1$) right-hand-side variables, which mechanically makes the policy rule forward-looking, though with the implicit assumption of perfect one-period foresight. MANR estimated the asymmetric GDP-gap threshold at approximately 1 percentage point, meaning that the PBoC tolerates small overshoots in output growth. Notably, only the coefficient on the negative GDP gap (below-target growth) is statistically significant, a finding we replicate in our FR007 specification (Appendix @tab:fr007-policy-rule). MANR also document a positive CPI response to contractionary monetary policy shocks, which they attribute to the large weight of housing-related costs (rents and owner-occupied equivalent) in the Chinese CPI, showing that the residential CPI sub-index rises more than headline CPI after a tightening. We obtain the same pattern under both narrative and HFI identification and discuss it in the results section.

=== Our Specification <sec:narrative-spec>

We combine elements from CXZ (2025) and MANR (2026). Like CXZ, we use a market interbank repo rate rather than the PBoC's administered 7-day reverse repo rate: the latter changes only a handful of times over the sample and is close to a step function at monthly frequency, whereas the market rate moves continuously with the policy stance. Our monthly policy rule is estimated on FR007, the 7-day interbank repo fixing rate, which is closely related to the R007 used by CXZ:

$ "FR007"_t = alpha + rho dot "FR007"_(t - 1) + beta_pi dot "cpi_gap"_(t - 1)
  quad + beta_y^(+) dot "gap_pos"_(t - 1) + beta_y^(-) dot "gap_neg"_(t - 1) \
  quad + beta_e dot "fx_gap"_(t - 1) + epsilon_t^"MP" $

where:

- $"cpi_gap"_t = pi_t - pi^*_t$, with $pi^*_t$ the annual CPI target from the Government Work Report (stepping in March at each NPC announcement, not January).
- $"gdp_gap"_t = g_t - g^*_t$, where $g_t$ is a monthly real GDP proxy constructed via the #cite(<StockWatson2010>, form: "prose") distribution method (which will be discussed in more details in the data section and appendix), and $g^*_t$ is the GWR growth target.
- $"gap_pos"_t$, $"gap_neg"_t$: asymmetric split of the GDP gap around a 1pp threshold.
- $"fx_gap"_t$: a post-2006 indicator (after the end of the fixed exchange rate regime) interacting the change in the central parity rate with the spot–parity deviation.

The residual $hat(epsilon)_t^"MP"$ is the narrative monetary policy shock series.


#figure(
  image("outputs/robustness/2025/FR007_residuals_comparison.png", width: 92%),
  caption: [Narrative monetary policy shock series from the FR007 policy-rule residuals, 2002–2025.],
) <fig:narrative-shock-series>


=== Why FR007 as the Policy Indicator <sec:why-fr007>

We retain FR007 rather than the CMPI on the left-hand side for two reasons. First, FR007 is the actual market rate that anchors the HFI surprises downstream, maintaining internal consistency between the two shock identification strategies. Second, while the official 7-day reverse repo rate became the PBoC's primary signaling tool only after 2015, the market FR007 has reflected interbank liquidity conditions and responded to all PBoC operations throughout the sample, including RRR adjustments and benchmark rate changes in the pre-2015 era. FR007 is not the policy instrument per se in the early sample; rather, it transmits whatever instrument the PBoC was using at the time, consistent with the use of FR007 in #cite(<ChenXiaoZha2025>, form: "prose"). Appendix @tab:fr007-pre2015-policy-response documents this pre-2015 responsiveness.

=== Critique of the CMPI Approach <sec:cmpi-critique>

While the CMPI solves the problem of an ever-changing policy toolkit by aggregating all instruments into a single index, three features limit its usefulness for our counterfactual exercise.

First, *interpretability*: the counterfactual shock $tilde(nu)$ applied to the CMPI lacks a transparent economic interpretation. A one-unit CMPI shock does not correspond to any specific policy action; it is a weighted average of deviations from trend across heterogeneous instruments. In contrast, a shock to FR007 maps directly onto an interbank rate movement.

Second, *cross-validation with HFI*: most PBoC policy tool changes are announced outside normal trading hours, so the market reaction to changes in individual tools cannot be cleanly isolated in daily data using a close-to-close HFI window. The CMPI, by construction, aggregates these tools and therefore cannot be externally validated by high-frequency market surprises in the way that FR007 can.

Third, *equal weights are atheoretical*: MANR assigns $1 / abs(N_t)$ weight to each instrument active at date $t$, where $abs(N_t)$ is the number of active instruments. This treats a 25bp RRR cut, which directly affects trillions of yuan in required reserves, identically to a 10bp adjustment in an obscure short-term lending facility rate. There is no theoretical or empirical basis for this assumption. A potential improvement would be to weight instruments by their associated liquidity impact or to use a factor model to extract a common policy component, but we leave this for future work.


== High-Frequency Identification <sec:hfi>

=== Background

High-frequency identification of monetary policy shocks exploits the assumption that, within a narrow window around a policy announcement, movements in market interest rates are dominated by the surprise component of the policy action. This approach, developed for the US context by #cite(<Kuttner2001>, form: "prose"), #cite(<GSS2005>, form: "prose"), and others, has been adapted to China by #cite(<DasSong2023>, form: "prose"), who used daily changes in interest rate swaps (IRS) on FR007 around PBoC announcement dates. #cite(<HeEtAl2023>, form: "prose") propose a two-stage HFI procedure: in the first stage, they purge raw market surprises of any PBoC information effects by projecting them onto a broad set of macroeconomic releases; in the second stage, the cleaned surprises serve as instruments in a structural VAR. This two-stage design addresses the concern that central bank announcements convey information about economic conditions beyond the policy action itself. A distinct approach uses London copper prices as an outside instrument for Chinese monetary policy, exploiting China's dominant role in global commodity demand (#cite(<GurkaynakIpekRicco2026>, form: "prose")).



=== Our HFI Specification

We identify monetary policy surprises as the daily close-to-close change in FR007 on dates when the PBoC announces a change to one of its core policy instruments. In contrast to studies using FR007 IRS quotes, We use daily spot FR007 because a consistent historical IRS series was not available for the full sample:

$ "shock"_t = ("FR007"_t - "FR007"_(t - 1)) dot bold(1)_(t in cal(E)) $

where $cal(E)$ is the set of policy event dates. The core instruments tracked are:

- 7-day reverse repo rate (OMO), the primary short-term policy rate post-2016
- 1-year Medium-term Lending Facility (MLF), introduced in 2014
- 1-year Loan Prime Rate (LPR), which replaced the benchmark lending rate in August 2019
- Reserve Requirement Ratio for large financial institutions (RRR)
- Benchmark deposit and lending rates (pre-2015, before rate liberalization)

Event dates are sourced from PBoC announcements collected via Wind. We restrict to dates on which a rate _change_ occurs; dates with announcements confirming no change are excluded because they generate minimal market surprise in the close-to-close window.

Daily shocks are summed to monthly frequency for use in the BVAR. This summation maintains a linearity assumption: transmission is additive across within-month shocks. If transmission is state-dependent, sign-asymmetric, or size-nonlinear, the monthly aggregation may introduce measurement error. We flag this as a maintained assumption rather than attempt to address it within the current framework.


#figure(
  image("outputs/figures/monthly_hfi_policy_change_shock_series.png", width: 92%),
  caption: [Monthly rate-change-only HFI shock series, 2002–2025.],
) <fig:hfi-policy-change-shocks>


=== Complementarity of Narrative and HFI Shocks

The two shock series serve distinct identification roles. The narrative shock is identification-by-construction: residuals from an estimated policy rule, capturing the unsystematic component of interest rate movements after controlling for the PBoC's reaction to inflation, growth, and exchange rate gaps. The HFI shock is identification-by-window: the market surprise within a narrow event window, with no assumption about the policy reaction function. The two approaches are complementary, not substitutes, and it is this complementarity that motivates using both as inputs to the counterfactual. 

=== Limitations and Potential Improvements <sec:hfi-limits>

Several limitations of our HFI implementation merit acknowledgment.

_IRS vs. raw FR007._ Ideally, the HFI surprise would be measured using changes in the 1-year interest rate swap on FR007, which is more forward-looking and less affected by daily PBoC liquidity operations than raw FR007. #cite(<DasSong2023>, form: "prose") use IRS for this reason. We use raw FR007 due to data access constraints (full hourly IRS history requires access to the China Foreign Exchange Trade System).


_Mid-month contamination._ PBoC policy announcements, particularly MLF operations, tend to cluster around the 15th of each month, coinciding with NBS releases of major macroeconomic indicators (CPI, industrial production, etc.). This co-timing raises the concern that the HFI surprise reflects the market's joint reaction to the policy action and the macro data release, rather than the policy surprise alone. The Wind economic calendar available in our files begins only on January 25, 2007, so it does not cover the full HFI sample; within the covered period, @tab:hfi-policy-macro-overlap compares the broad all-announcement series with the preferred rate-change-only series. Addressing this contamination rigorously would require intraday IRS data and a complete macroeconomic calendar for the full sample period.

== Impulse Response Estimation

The impulse responses used to populate the transmission maps ($Pi$ matrices) are estimated via two Bayesian SVARs with instrumental-variable identification. The narrative shock residuals $hat(epsilon)_t^"MP"$ serve as the external instrument for the FR007 equation in one estimation, while the monthly-aggregated HFI series serves as the external instrument in the other. The resulting two IRF sets jointly define the baseline policy-transmission map used in the counterfactual exercise.

Both IRF VARs contain the five variables whose responses enter the counterfactual: monthly real GDP growth, CPI inflation, FR007, REER year-on-year growth, and industrial value added growth. Each has 6 lags and a Minnesota prior with overall tightness $lambda = 0.2$. Responses are normalized to a 1pp increase in FR007 on impact and computed to a horizon of 48 months, with 5,000 posterior draws per identification scheme. The IRF VARs are smaller than the 7-variable BVAR used for the baseline forecast (@sec:baseline), but they include the same monthly COVID dummies (January–April 2020 and January–March 2021), each with a loose prior. Each dummy absorbs its month's residual, so these months do not inform the estimated dynamics or the identification of the policy shock. They still enter as lags for the following months.
The two VARs serve different purposes. The baseline VAR has to forecast the economy, so it includes M2 and U.S. industrial production as additional predictors. The IRF VARs only have to deliver the causal responses of the variables that enter the loss.

Both identification schemes yield a positive short-run CPI response to contractionary monetary policy shocks. We return to its interpretation below.


== Baseline Economic Forecast <sec:baseline>

The baseline forecast is constructed from a 7-variable Bayesian VAR with 6 lags estimated at monthly frequency. The variables are: monthly real GDP (constructed via Stock and Watson 2010 interpolation), CPI year-on-year, FR007, M2 year-on-year growth, RMB REER year-on-year, US industrial production year-on-year, and industrial value added year-on-year. The estimation sample runs from 2002 to 2022 for the primary specification, with a 2002-2025 sample used as a robustness check. COVID dummies are included in all specifications.


The estimated monthly BVAR is:

$ y_t = c + sum_(ell = 1)^6 A_ell y_(t - ell) + sum_(k = 1)^7 d_k D_t^("covid", k) + u_t, $

where $D_t^("covid", k)$ are monthly dummies for January--April 2020 and January--March 2021. The 2021 dummies absorb the base effect of the 2020 lockdown on year-on-year growth rates (industrial production grew 35% year-on-year in January--February 2021). As a robustness check, we extend the dummies to every month from January 2020 to June 2021, in both the baseline BVAR and the IRF VARs (@tab:cf-robustness). We use a Minnesota-type prior following #cite(<GiannoneLenzaPrimiceri2015>, form: "prose"), as adopted by MANR (2026). The Minnesota prior addresses parameter proliferation, with 7 variables, 6 lags, a constant and seven COVID dummies, the system has 50 regressors per equation, by shrinking coefficients toward a random-walk prior (own first lag = 1, all other coefficients = 0), with tightness declining harmonically in the lag order. This is the standard motivation for Bayesian shrinkage in richly parameterized macro VARs.

CMW (2026) use the language of the Wold representation to establish the theoretical validity of the counterfactual (Proposition 1). In practice, the computational object is simply the iterated BVAR forecast, which is equivalent to the Wold representation under invertibility. Since the counterfactual projection begins after 2020, the COVID dummies are zero over the forecast horizon. The baseline projection at horizon $h$ from date $t^*$ is therefore:

$ hat(y)_(t^* + h) = hat(c) + sum_(ell = 1)^6 hat(A)_ell hat(y)_(t^* + h - ell), quad h = 1, 2, dots, H $

with $H = 120$ months (10 years).

== Counterfactual Construction

=== Setup

The counterfactual combines three objects from the preceding sections:
- baseline forecast paths $pi^"base", y^"base", i^"base"$;
- transmission maps $Pi_pi, Pi_y, Pi_i, Pi_e$ linking the narrative and HFI shocks to each variable, whose columns are the estimated IRFs;
- policy targets $pi^*, y^*$ from the Government Work Report.

Each year's CPI and GDP targets apply from March, when the GWR is announced. The previous year's targets apply in January and February.

The counterfactual window is January 2023 to December 2025, so $T = 36$. Following MW2023 and CMW2026, the policy shocks are all dated at the forecast date, January 2023: one narrative shock and one HFI shock. No further shocks arrive later in the window. The loss is evaluated over the window plus $P = 12$ further months, so that effects arriving shortly after the window still count. Targets in these months are held at their 2025 values. The IRF horizon of 48 months covers the full $T + P$ evaluation period, so no response is truncated.

We solve for the shock vector

$ tilde(nu) =
  mat(
    tilde(nu)^N;
    tilde(nu)^H
  )
  in RR^2, $

where $tilde(nu)^N$ is the size of the narrative shock and $tilde(nu)^H$ that of the HFI shock. Counterfactual paths are the baseline plus the transmission:

$ tilde(pi) = pi^"base" + Pi_pi tilde(nu), quad tilde(y) = y^"base" + Pi_y tilde(nu), quad tilde(i) = i^"base" + Pi_i tilde(nu) $

Each transmission map places the two impulse responses side by side,

$ Pi_pi = [theta_pi^N | theta_pi^H], quad Pi_pi tilde(nu) = theta_pi^N tilde(nu)^N + theta_pi^H tilde(nu)^H, $

with the same construction for output, FR007, and the exchange rate. Each $Pi$ matrix is therefore $(T + P) times 2$, and row $t$ gives the responses at horizon $t - 1$. All paths and effects are reported for the $T$ window months only. Because only two shocks are available, the counterfactual FR007 path is restricted to combinations of two impulse-response shapes, and a targeting rule can only be approximated.

=== Loss Function <sec:loss>

The two shock sizes are chosen to minimize:

$ cal(L)(tilde(nu)) = lambda_pi abs(tilde(pi) - pi^*)^2 + lambda_y abs(tilde(y) - y^*)^2 + lambda_i abs(Delta tilde(i))^2 + lambda_e abs(Pi_e tilde(nu))^2 $

where the norms run over the $T + P$ evaluation months. The terms penalize:
+ CPI deviation from the GWR inflation target;
+ GDP deviation from the GWR growth target;
+ abrupt changes in FR007 (interest-rate smoothing);
+ policy-induced exchange-rate instability.

The exchange-rate term (4) measures instability as the deviation of REER year-on-year growth from its baseline path that the policy shocks themselves generate, $Pi_e tilde(nu)$. Movements of the REER already present in the baseline forecast are not penalized. They reflect shocks that occurred before the counterfactual window, such as the 2022 depreciation, which policy chosen from 2023 onward cannot undo.

The weights $lambda_pi, lambda_y, lambda_i, lambda_e$ define the targeting rule. Following CMW2026, the discount factor is set to 1.

*A penalized variant.* The two impulse responses differ, so the optimizer can combine large narrative and HFI shocks of opposite sign and exploit the _difference_ between them as if it were an additional policy instrument. As a robustness check (@sec:penalty), which is not part of the CMW2026 procedure, we therefore add the term $lambda_nu abs(Sigma^(-1) tilde(nu))^2$ with $lambda_nu = 1$, where $Sigma = "diag"(sigma_N, sigma_H)$ scales each shock by the standard deviation of that identified shock, measured in the same units as $nu$ (a unit raises FR007 by 1pp on impact). Assuming invertibility, it equals $(b' Omega_u^(-1) b)^(-1\/2)$, where $b$ is the impact vector of the IV-SVAR and $Omega_u$ the covariance matrix of its reduced-form residuals. The standard deviation of the instrument itself is not used because the instrument is in different units: the first-stage coefficient of the HFI series is about 0.33. Over 2002–2022, $sigma_N = 0.48$pp for narrative shocks and $sigma_H = 0.38$pp for HFI shocks. A one-standard-deviation shock then costs as much as a 1pp CPI miss in a single month.

We consider three targeting rules:

1. *CPI only*: $lambda_pi = 1, lambda_y = 0, lambda_i = 1, lambda_e = 0$
2. *CPI + GDP*: $lambda_pi = 1, lambda_y = 1, lambda_i = 1, lambda_e = 0$
3. *CPI + GDP + REER*: $lambda_pi = 1, lambda_y = 1, lambda_i = 1, lambda_e = 1$

The third rule is the closest approximation to the PBoC's multi-objective mandate, and we refer to it as the full specification. A variant with a doubled inflation weight ($lambda_pi = 2$) is reported as a robustness check.

=== Solution

Because the counterfactual paths are linear in $tilde(nu)$ and the loss is quadratic, the problem reduces to a weighted least-squares system:

$ tilde(nu)^* = arg min_(tilde(nu)) cal(L)(tilde(nu)) = A_"stack" backslash b_"stack" $

where

$ A_"stack" =
  mat(
    sqrt(lambda_pi) Pi_pi;
    sqrt(lambda_y) Pi_y;
    sqrt(lambda_i) D Pi_i;
    sqrt(lambda_e) Pi_e
  ),
  quad
  b_"stack" =
  mat(
    sqrt(lambda_pi) (pi^* - pi^"base");
    sqrt(lambda_y) (y^* - y^"base");
    sqrt(lambda_i) (d_"anchor" - D i^"base");
    0
  ). $

Here $D$ is the anchored first-difference operator for FR007, with $d_"anchor" = (i_"last", 0, dots, 0)'$ ensuring continuity from the last observed interest rate into the first counterfactual month. Stacking works because each term in the original loss can be written as the squared norm of one weighted linear residual in $tilde(nu)$; concatenating those residuals gives

$ cal(L)(tilde(nu)) = abs(A_"stack" tilde(nu) - b_"stack")^2, $

so minimizing the original policy objective is exactly equivalent to solving one ordinary least-squares problem. $A_"stack"$ has two columns and $4(T + P)$ rows, so the system is overdetermined and has a unique solution. The penalized variant appends the two rows $sqrt(lambda_nu) Sigma^(-1)$, with zeros in $b_"stack"$. The Julia implementation follows this stacked-system construction directly.

For a three-month horizon, the inflation transmission map has the schematic form

$ Pi_pi =
  mat(
    theta_0^N, theta_0^H;
    theta_1^N, theta_1^H;
    theta_2^N, theta_2^H
  ),
  quad
  tilde(nu) =
  mat(
    tilde(nu)^N;
    tilde(nu)^H
  ). $

The first column is the response to the narrative shock and the second the response to the HFI shock, both occurring in the first month.

=== Reported Effects, Inference, and Price-Puzzle Diagnostics <sec:puzzle-diagnostics>

*Policy-induced effects.* The baseline BVAR overpredicts realized CPI after 2022 (@sec:baseline-forecast). As a result, counterfactual CPI _levels_ cannot be compared with realized CPI. The main object we report is therefore the policy-induced effect: the counterfactual minus the baseline, $Delta pi = Pi_pi tilde(nu)$, and likewise for the other variables, averaged over 2023–2025. We compare it with the gap between the GWR target and baseline CPI, which is the part of the target miss that the counterfactual is asked to close. Throughout, the baseline is anchored on the BVAR forecast, as in CMW (2026), and not on realized data.

*Posterior bands.* To account for uncertainty in the transmission maps, we pair the $k$-th posterior draw of the narrative IRFs with the $k$-th draw of the HFI IRFs. We rebuild the maps from each pair and re-solve the counterfactual, holding the baseline forecast fixed. For each targeting rule, this gives a posterior distribution of the window-average effect $Delta pi$. We report its median and 68% band, together with the posterior probability that $Delta pi$ closes at least half of the CPI gap. The bands reflect uncertainty about transmission only, not uncertainty about the baseline.

*Ease-only restriction.* Both IRF sets show a positive short-run CPI response to a tightening (@sec:irf). An unrestricted optimizer can therefore raise CPI by _raising_ the policy rate. To show how much of each counterfactual relies on this, we re-solve the problem with a one-sided constraint: in every month in which baseline CPI is below target, the policy-induced FR007 deviation must be non-positive,
$ (Pi_i tilde(nu))_t <= 0 quad "for all" t "with" pi_t^"base" < pi_t^*. $
In months with baseline CPI at or above target, the rate is unrestricted in either direction. The condition is set on baseline CPI rather than counterfactual CPI, so the constraint set is fixed and the problem remains a convex quadratic program, which we solve with OSQP. "Easing" is measured relative to the baseline FR007 forecast. The constraint applies to the combined FR007 path, so the two shocks can still have opposite signs as long as their combined effect on FR007 is non-positive. With only two shocks the restriction is demanding: when no non-trivial combination satisfies it in all constrained months, the solution is no change in policy.

*Price puzzle removed.* As a bound that does not depend on the source of the price puzzle, we set the CPI response to zero over the leading horizons in which the point-estimate CPI IRF is positive, and re-solve. In the 2002–2022 sample these are the first 15 months for the narrative IRF and the first 16 months for the HFI IRF. Later horizons are left unchanged. The same horizons are zeroed in every posterior draw. Only the CPI response is modified; the GDP, FR007, and REER responses are unchanged. Suppose the short-run increase in CPI after a tightening is not a genuine policy effect, for instance because it reflects measurement of housing costs. Then the puzzle-removed counterfactual measures what the remaining rate transmission can deliver.

*Single-identification variants.* Finally, we solve each rule using only the narrative map, $Pi^N$, or only the HFI map, $Pi^H$. This shows how much the joint solution depends on combining the two identification schemes.

= Data Construction <sec:data>

== Monthly GDP Construction

Because official real GDP is available only quarterly, we construct a monthly proxy using the #cite(<StockWatson2010>, form: "prose") distribution method. Quarterly GDP is allocated across months using expenditure-side monthly indicators and a state-space model that preserves exact quarterly aggregation. The full indicator set, implementation, and validation checks are reported in @app:monthly-gdp.

#figure(
  image("outputs/diagnostics/gdp_quarterly_vs_proxy_monthly.png", width: 92%),
  caption: [Reported quarterly real GDP growth and the Stock-Watson distributed monthly GDP proxy.],
) <fig:gdp-proxy-validation>

_Robustness to GDP construction._ Because the inferred monthly path depends on the indicator set used for distribution, @app:monthly-gdp reports the decomposition and validation checks.

#line(length: 100%)

== Baseline Forecast BVAR Variables

The 7-variable BVAR is estimated at monthly frequency with the following variable ordering:

$ y_t = (g_t, "IP"_t, pi_t, i_t, m_t, e_t, y_t^("US"))' $

The variable set balances the need to represent output, prices, monetary conditions, and the external environment against Chinese data constraints. GDP is the loss-function output measure, IVA provides an independent monthly activity signal, M2 captures the quantity dimension of transmission, the REER captures the external channel, and U.S. industrial production controls for foreign demand. Full variable definitions, transformations, and sources are reported in @app:bvar-vars.


== Policy Targets from the Government Work Report

The GWR CPI and GDP growth targets define the counterfactual benchmarks ($pi^*_t$, $g^*_t$). Targets step in March, ranges are coded at their midpoint, and years without a newly announced target carry forward the previously operative benchmark so that the target series remains continuous. The complete target construction is documented in @app:gwr-targets. For the narrative rule, the exchange-rate gap uses the bilateral CNY/USD rate because a full-sample CFETS-basket measure is not available.


== CMPI Reconstruction

The Composite Monetary Policy Indicator (CMPI) of #cite(<MirandaAgrippinoNenovaRey2026>, form: "prose") aggregates deviations from trend across the PBoC's full instrument toolkit into a single index. We reconstruct it through 2025 using the MANR instrument categories; the full extracted panel is reported in the appendix.

The CMPI is used only as a price-puzzle diagnostic; the main counterfactual uses the joint FR007-based transmission map built from narrative and HFI shocks. The reason is that the counterfactual requires shocks on a variable with transparent economic interpretation: a one-unit FR007 shock maps to a basis-point interbank rate movement, while a one-unit CMPI shock is a weighted average across heterogeneous instruments with no direct policy interpretation. The CMPI enters the BVAR in the robustness specification as an additional variable, with a separate policy rule estimated on CMPI instead of FR007; the resulting shock series is compared with the FR007 narrative shock in @fig:cmpi-vs-fr007-narrative-shocks.

= Results

== Impulse Responses <sec:irf>

=== Narrative Identification <sec:irf-narrative>

@fig:narrative-irfs reports impulse responses of monthly GDP, CPI, the real effective exchange rate (REER), and industrial production (IP) to a 1 percentage point contractionary shock to FR007, identified using the narrative residuals from the policy rule. The shock is normalized so that FR007 rises by 1pp on impact.

Real GDP rises by about 0.15pp on impact, turns negative in the second month, reaches a trough of roughly −0.45pp around the fourteenth month, and recovers gradually thereafter. The initial positive response is consistent with two non-exclusive interpretations: a residual information effect, in which a rate hike signals confidence in underlying growth, and a monthly-frequency timing effect, in which output is still expanding within the month when the PBoC tightens.

CPI rises to a peak of approximately 0.3pp around the fifth month before declining through zero near the fifteenth month and reaching a trough of roughly −0.15pp around the second year. This positive CPI response to a contractionary shock is a price puzzle that mirrors the finding in #cite(<MirandaAgrippinoNenovaRey2026>, form: "prose"), who report a peak of approximately 0.5pp with a zero crossing around the twelfth month using CMPI-based identification. Following MANR, we interpret the puzzle not as a misspecification but as reflecting the large weight of housing-related costs in the residence component (居住类) of the Chinese CPI: MANR show that the residential CPI sub-index rises more than headline CPI after a tightening and remains positive for longer. The puzzle is much smaller under the CMPI-based IRFs (Appendix @app:cmpi-irfs), where a broader policy indicator that also captures non-rate instruments yields a substantially smaller initial CPI increase and a more conventional negative response within five months.

The real effective exchange rate appreciates, consistent with standard theory: the REER rises to a peak of approximately 1.2pp around the eleventh month before reverting toward zero. Industrial production, included both as a robustness check on the GDP response and as an input to the counterfactual, declines from the start, with a trough of roughly −0.9pp around the sixteenth month. The IP response is roughly double the GDP response in magnitude, which likely reflects the higher cyclical sensitivity of industrial output relative to services-inclusive GDP in the Chinese economy.

#figure(
  image("outputs/main_results/2022/irf_bvar_iv_svar.png", width: 92%),
  caption: [Impulse responses to a 1 percentage point contractionary narrative FR007 shock, BVAR estimated through 2022.],
) <fig:narrative-irfs>


=== High-Frequency Identification

@fig:hfi-irfs reports the corresponding IRFs using the rate-change-only HFI shock series. The medium-run dynamics are broadly consistent with the narrative identification: GDP reaches a trough of approximately −0.5pp around the fifteenth month, CPI peaks at 0.5pp around the fourth month and crosses zero near the sixteenth month, and the REER peaks at about 1.6pp around the tenth month. The principal discrepancy is in the short run. Under HFI identification GDP jumps by about 1.4pp on impact, while IP falls by about 1.2pp, which we attribute to known measurement issues in the monthly HFI series: contamination from the overlap between PBoC announcement dates and NBS macro data releases (see @sec:hfi and @tab:hfi-policy-macro-overlap), and the noise introduced by aggregating daily close-to-close changes to monthly frequency.

The convergence of medium-run responses across two independent identification strategies, one exploiting the systematic policy rule, the other exploiting announcement-day market movements, supports combining them within the counterfactual transmission map. The narrative series is more stable in the short run, while the HFI series contributes a complementary announcement-window measure of policy surprises. The resulting joint map should still be interpreted cautiously because the HFI block is noisier at short horizons, but the common medium-run pattern is precisely what makes the two approaches useful together rather than merely as substitutes.

#figure(
  image("outputs/main_results/2022/irf_hfi_shock_policy_change.png", width: 92%),
  caption: [Impulse responses to a 1 percentage point contractionary rate-change-only HFI shock, BVAR estimated through 2022.],
) <fig:hfi-irfs>

=== Subsample Comparison

Subsample estimation compares the benchmark-rate era (2002–2015) with the FR007-corridor era before the counterfactual window (2015–2022). The 2015–2022 estimates are much less precise. Their credible bands are several times wider than in the 2002–2022 sample, the short-run price puzzle disappears at the point estimate, and the CPI response at one to three years turns positive, with medians close to zero. The post-2015 window contains only 96 monthly observations for a 6-lag specification, and the HFI rate-change instrument is weak in it (first-stage F-statistic 4.3, against 13.0 in the 2002–2022 sample). We therefore read the subsample evidence as imprecise rather than as indicating weaker or stronger transmission, and use the 2002–2022 sample as the primary specification. @sec:robustness reports the counterfactual with the 2015–2022 IRFs. The narrative subsample figures appear in @fig:narrative-irfs-seg-2002-2015 and @fig:narrative-irfs-seg-2015-2022; the HFI counterparts appear in @fig:hfi-irfs-seg-2002-2015 and @fig:hfi-irfs-seg-2015-2022.


== Baseline Forecast <sec:baseline-forecast>

The counterfactual requires a no-policy-change baseline, the BVAR's iterated forecast from the end of the estimation sample. We estimate the BVAR through 2022 and generate recursive forecasts for 2023-2025.

The baseline over-forecasts activity. Over 2023–2025 it projects average GDP growth of 6.05% and IP growth of 6.66%, against realized averages of 5.12% and 5.32%. Part of this overshoot comes from the May 2020 – June 2021 rebound months, which the targeted COVID dummies leave in the estimation sample: with one dummy for every month from January 2020 to June 2021, the baseline GDP forecast falls to 4.69% (@sec:robustness). The FR007 forecast stabilizes around 2.5%, substantially above the declining realized path toward approximately 1.5% by end-2025, reflecting the BVAR's inability to anticipate the post-2022 easing cycle, which is precisely the policy variation the counterfactual is designed to evaluate. The REER forecast exhibits a similar upward drift relative to realized values.

The CPI forecast merits particular attention. The BVAR projects average CPI of 1.63% over 2023–2025, against realized values near zero (0.18% on average). Even when the BVAR is re-estimated through 2025, the out-of-sample CPI forecast averages 1.10%, still well above realized inflation (Appendix @fig:bvar-cpi-forecast-2025). This persistent overprediction is not surprising: the BVAR is estimated on a sample in which CPI rarely approached zero and never sustained a prolonged period of near-deflation. It has a direct consequence for the counterfactual, which is built on the baseline and therefore cannot account for the part of the shortfall that the baseline did not foresee. For this reason we report the counterfactual as a policy-induced effect, the counterfactual minus the baseline, and compare it with the gap between the GWR target and baseline CPI rather than with realized CPI (@sec:puzzle-diagnostics).

#figure(
  image("outputs/diagnostics/2022/bvar_gdp_forecast.png", width: 92%),
  caption: [BVAR GDP forecast vs. realized values, 2022 estimation sample, recursive out-of-sample 2023–2025.],
) <fig:bvar-gdp-forecast-2022>

#figure(
  image("outputs/diagnostics/2022/cpi_forecast_vs_actual_until_2026.png", width: 92%),
  caption: [BVAR CPI forecast vs. realized values, 2022 estimation sample, recursive out-of-sample 2023–2025.],
) <fig:bvar-cpi-forecast-2022>

== Counterfactual <sec:counterfactual>

We report counterfactual results for three targeting rules, from the most to the least comprehensive in terms of the PBoC's objectives. All three include the FR007 smoothing term ($lambda_i = 1$). As explained in @sec:puzzle-diagnostics, the main object is the policy-induced effect, the counterfactual minus the BVAR baseline, averaged over 2023–2025.

The relevant benchmark is the gap between the GWR target and baseline CPI. Over 2023–2025 the CPI target averages 2.72%, baseline CPI averages 1.63%, and realized CPI averages 0.18%. The 2.5pp shortfall of realized CPI against the target therefore has two parts. The 1.4pp gap between baseline and realized CPI is outside the reach of the counterfactual by construction: the pre-2023 dynamics embedded in the BVAR did not anticipate it. The remaining 1.1pp is the shortfall that would have remained even if the economy had followed the baseline forecast. This is the gap the counterfactual is asked to close.

@tab:cf-summary reports the policy-induced effects for all three rules under the main specification, the ease-only restriction, and with the price puzzle removed. The 2025-sample counterpart is @tab:cf-summary-2025, and further robustness variants are in @tab:cf-robustness.

#include "outputs/main_results/tables/cf_summary_s2022.typ"

=== Full Specification: CPI + GDP + REER <sec:cf-full>

The full specification ($lambda_pi = lambda_y = lambda_i = lambda_e = 1$) is the closest approximation to the PBoC's multi-objective mandate: price stability, output growth, and exchange-rate stability. Under this rule, rate policy leaves CPI essentially unchanged. The point estimate of the policy-induced CPI effect is +0.04pp, and the posterior median is +0.10pp, with a 68% band of −0.01 to +0.34pp. The posterior probability that the effect closes at least half of the 1.1pp gap is 0.05. The recovered shocks are 0.13pp (narrative) and 0.71pp (HFI), at most 1.8 standard deviations.

The optimizer does not ease. FR007 is about 0.6pp above the baseline forecast in January 2023, and the difference fades to less than 0.2pp by the end of that year, averaging 0.12pp over the window (@fig:cf-full-2022). The reason is the output objective: baseline GDP growth averages 6.05% over 2023–2025, about 1pp above the 5% target, so the rule tightens to cool output (policy-induced GDP effect −0.15pp). The small CPI effect is positive in 2023 (+0.25pp on average), through the price puzzle, and slightly negative afterwards. The exchange-rate term limits the tightening: the policy-induced REER appreciation is 0.4pp, against 1.6pp under the CPI + GDP rule.

The counterfactual FR007 path also lies above the realized path, which averaged 1.95%. This should not be read as evidence that realized policy was too loose. The rule responds to the baseline's forecast of GDP above target, while realized GDP growth came in at 5.1%, close to target, and realized CPI far below it. Under a wider COVID-dummy window the baseline GDP forecast falls to 4.7% and the tightening disappears (@sec:robustness), while the CPI effect remains small.

#figure(
  image("outputs/main_results/2022/cnfctl_scenario_cpi_plus_gdp_plus_reer_2023_s2022.png", width: 100%),
  caption: [Counterfactual paths under the full specification ($lambda_pi = lambda_y = lambda_i = lambda_e = 1$, CPI + GDP + REER targeting), BVAR estimated through 2022. Shaded band: 68% posterior interval. Dashed: BVAR baseline forecast. Dotted red: GWR target.],
) <fig:cf-full-2022>

=== Where the CPI Gains Come From: CPI + GDP and CPI Only <sec:cf-narrow>

Dropping objectives from the rule produces larger CPI effects, but only with shocks far outside historical experience. Under CPI + GDP targeting ($lambda_e = 0$), the policy-induced CPI effect is +0.13pp (posterior median +0.29pp). FR007 jumps 2.6pp above the baseline in January 2023, from an HFI shock of 2.1pp (5.6 standard deviations). CPI is 0.93pp higher in 2023, through the price puzzle, and lower than the baseline in 2024 and 2025 (@fig:cf-cpi-gdp-2022).

Under CPI-only targeting ($lambda_y = lambda_e = 0$), the effect is +0.52pp (median +0.68pp) and FR007 starts 1.6pp below the baseline (@fig:cf-cpi-only-2022). This path is the difference between two very large shocks, −11.1pp narrative and +9.5pp HFI, each more than 20 standard deviations. The solution exploits the gap between the two sets of impulse responses. With either shock alone the effect is at most +0.09pp, and with shock size penalized it is +0.03pp (median +0.20pp). We therefore do not read it as an effect that rate policy could have delivered.

The two diagnostics of @sec:puzzle-diagnostics point the same way (@fig:cf-puzzle-diagnostics):
- *Ease-only.* When the rate may not rise above the baseline in months with CPI below target, the posterior median CPI effect is zero under all three rules: in most draws the restriction leaves little or no room to move the two shocks. At the point estimate, the effects are +0.08pp under the full specification and +0.15pp under CPI + GDP. The CPI-only point solution already satisfies the restriction, but it is the pair of very large shocks described above.
- *Price puzzle removed.* With the leading positive CPI responses set to zero, the CPI + GDP effect is −0.18pp (median −0.03pp) and the CPI-only effect +0.12pp (median +0.31pp).

This also clarifies the role of the exchange-rate objective. Under CPI + GDP targeting, the tightening appreciates the REER by 1.6pp relative to the baseline. Adding the exchange-rate term penalizes that appreciation and limits the incentive to raise CPI through the price puzzle.

#figure(
  image("outputs/main_results/2022/cnfctl_scenario_cpi_plus_gdp_targeting_2023_s2022.png", width: 100%),
  caption: [Counterfactual paths under CPI + GDP targeting ($lambda_pi = lambda_y = lambda_i = 1, lambda_e = 0$), BVAR estimated through 2022. Shaded band: 68% posterior interval. Dashed: BVAR baseline forecast. Dotted red: GWR target.],
) <fig:cf-cpi-gdp-2022>

#figure(
  image("outputs/main_results/2022/cnfctl_scenario_cpi_targeting_2023_s2022.png", width: 100%),
  caption: [Counterfactual paths under strict CPI targeting ($lambda_pi = lambda_i = 1, lambda_y = lambda_e = 0$), BVAR estimated through 2022. Shaded band: 68% posterior interval. Dashed: BVAR baseline forecast. Dotted red: GWR target.],
) <fig:cf-cpi-only-2022>

=== How Much Could Rate Policy Have Done? <sec:cf-discussion>

Taken together, the results suggest that interest-rate policy could have achieved little under pre-2023 transmission. Under the full specification, the posterior probability of closing even half of the 1.1pp gap is 0.05, and the 95th percentile of the policy-induced CPI effect is 0.54pp, or 49% of the gap. With the price puzzle removed, no rule closes half of the gap even at the 95th percentile, and the probability of doing so is at most 0.04. Larger effects appear only under rules that require shocks far outside historical experience.

Four caveats apply to this reading:
- *The benchmark is the baseline, not realized data.* Counterfactual CPI levels are computed relative to a baseline that overpredicts realized CPI by 1.4pp, so levels should not be compared with realized inflation. Measured against the 2.5pp gap between the target and realized CPI, the policy-induced effects are smaller still.
- *The result is conditional on pre-2023 transmission.* The IRFs are estimated on 2002–2022. Re-estimating them on 2015–2022 also gives a small full-specification effect, but the instruments are weak in that subsample (@sec:robustness).
- *Only two policy paths are available.* A richer set of policy shocks, for instance anticipated shocks at longer horizons, could implement rate paths that the two identified shocks cannot. The results bound what these two shocks can deliver, not every conceivable rate path.
- *The output objective matters.* The GDP objective is not slack: the tightening under the full specification is driven by the baseline GDP forecast above target.

== Robustness <sec:robustness>

@tab:cf-robustness reports variants of the counterfactual on the 2022 sample. The main finding, a small CPI effect under the full specification and essentially none once the price puzzle is removed, holds in all of them.

*Loss-function weights.* Doubling the inflation weight ($lambda_pi = 2$) raises the posterior median of the full-specification CPI effect from +0.10pp to +0.17pp, and the probability of closing half of the gap from 0.05 to 0.09 (@app:sensitivity-lambda).

*Identification.* Using only the narrative shock or only the HFI shock gives full-specification CPI effects of +0.01pp and +0.04pp. Under the narrower rules the single-shock effects are also small: +0.02pp and +0.15pp under CPI + GDP, +0.01pp and +0.09pp under CPI only.

*Estimation sample.* @fig:cf-scenario-2025 and @tab:cf-summary-2025 report the counterfactual with the BVAR and IRFs estimated through 2025. The baseline CPI forecast is lower (1.10%), so the gap to target widens to 1.63pp. The full-specification CPI effect is +0.16pp (median +0.17pp), with a probability of closing half the gap of 0.02. In this sample the full specification needs shocks of up to 5.1 standard deviations, more than in the main sample. The CPI-only rule reaches +1.02pp, but with shocks of more than 30 standard deviations. With the price puzzle removed, the probability of closing half the gap is below 0.01 under every rule.

*COVID dummies.* Extending the dummies to every month from January 2020 to June 2021 changes the baseline more than the IRFs. Baseline GDP growth over 2023–2025 falls from 6.05% to 4.69%, closer to the realized 5.12%, and baseline CPI falls to 1.42%. The full specification then no longer tightens on average (FR007 0.13pp below baseline). Its CPI effect is +0.16pp (median +0.16pp, probability of closing half the 1.31pp gap 0.04). With the price puzzle removed it is +0.05pp (median +0.05pp). This variant also needs larger shocks, up to 6.6 standard deviations under the full specification.

*Post-2015 transmission.* Re-estimating both IRF sets on 2015–2022, with the baseline unchanged, gives a full-specification CPI effect of −0.03pp (median 0.00pp, 68% band −0.08 to +0.11pp). The subsample is short, and the HFI rate-change instrument is weak in it (first-stage F-statistic 4.3), so these results should be read with caution.

=== Shock-Size Penalty <sec:penalty>

The main specification places no restriction on the size of the two shocks, following CMW2026. This matters when a rule asks for more than the two impulse responses can deliver. The optimizer then takes large positions in both, and under CPI-only targeting takes them with opposite signs: −11.1pp narrative and +9.5pp HFI in the 2002–2022 sample. The two effects on FR007 largely offset, and what remains is the difference between two estimated responses, each with sampling error. Such a path is far outside the experience from which the responses were estimated.

As a check, we add the penalty $lambda_nu abs(Sigma^(-1) tilde(nu))^2$ of @sec:loss. It is not part of the CMW2026 procedure, and its weight is chosen rather than estimated, so we do not use it for the main results. @tab:cf-penalty compares no penalty with a light ($lambda_nu = 0.1$) and a unit ($lambda_nu = 1$) penalty.

#include "outputs/main_results/tables/cf_penalty.typ"

Three points follow. First, the full specification hardly depends on the penalty. In the 2002–2022 sample the median CPI effect moves from +0.10pp to +0.06pp and the largest shock from 1.8 to 1.0 standard deviations. In the 2025 sample, where the unpenalized solution needs shocks of 5.1 standard deviations, the unit penalty brings them to 1.5 and the median moves from +0.17pp to +0.10pp.

Second, the larger gains under the narrower rules do depend on large shocks. With a unit penalty, the median effect under CPI-only targeting falls from +0.68pp to +0.20pp in the 2002–2022 sample and from +1.10pp to +0.31pp in the 2025 sample. The probability of closing half of the gap falls from 0.63 to 0.16 and from 0.69 to 0.17. The average FR007 effect also changes sign, from a cut to an increase. Even a light penalty removes most of the CPI-only point estimate, although its shocks remain above five standard deviations.

Third, the penalty has a cost. It shrinks the counterfactual towards the baseline by construction, so a small effect under a penalized solve is partly imposed. The penalized results show what can be achieved with shocks of historically ordinary size. They do not show that larger policy changes would have been ineffective.

=== CMPI-Based Counterfactuals <sec:cmpi-cf>

As a diagnostic for the price puzzle, we also compute the counterfactual with transmission maps built from CMPI-identified IRFs, which show a shorter CPI puzzle and no initial positive responses of GDP and IP (@app:cmpi-irfs). The results are reported in @app:cf-cmpi. Under the full specification the CMPI-based CPI effect is −0.04pp, in line with the FR007-based results. Under CPI-only targeting it is +0.62pp, obtained with a modest easing in CMPI units and a shock of about six standard deviations, although the implied FR007 change is slightly positive (+0.13pp). Because a unit CMPI shock does not carry the same meaning as a unit FR007 shock, we treat these results as supporting evidence on the role of the price puzzle rather than as a co-equal specification.

=== Full-Sample Estimation <sec:full-sample>

#figure(
  image("outputs/main_results/2025/cnfctl_scenario_2023_s2025.png", width: 100%),
  caption: [Counterfactual paths under all three targeting specifications (rows: CPI targeting, CPI + GDP, CPI + GDP + REER), BVAR and IRFs estimated through 2025. Shaded band: 68% posterior interval. Dashed: BVAR baseline forecast. Dotted red: GWR target.],
) <fig:cf-scenario-2025>


= Discussion and Limitations <sec:discussion>

The counterfactual framework employed in this paper rests on several maintained assumptions, each of which bounds the scope of our conclusions. We discuss five limitations in turn, noting where each connects to potential extensions.

== Linearity of Transmission and the Lucas Critique

The approach assumes that the alternative rule can be reproduced by policy shocks under the prevailing regime, so that the estimated impulse responses remain valid. Dating all shocks at the forecast date lets agents respond to the whole implied rate path at once, but only the paths spanned by the two identified shocks are available. This assumption is defensible when the counterfactual represents a modest recalibration of existing instruments within the historical span of observed policy movements (@sec:assumptions). It becomes more tenuous as the counterfactual diverges from historical experience. Under the full specification the largest recovered shock is 1.8 standard deviations of the identified shock; under CPI + GDP and CPI-only targeting it is 5.6 and 25 (@tab:cf-summary), well outside the historical range. The solution also refers to a single forecast date: it does not re-optimize as forecasts are revised, as the historical-evolution exercise of CMW2026 does. Relatedly, the monthly aggregation of daily HFI shocks by summation maintains a linearity assumption: transmission is additive across within-month shocks. If transmission is state-dependent, sign-asymmetric, or size-nonlinear, as models with occasionally binding constraints or threshold effects would predict, the aggregated monthly shock may be a poor summary of the within-month policy impulse. Establishing the conditions under which the fixed-IRF assumption breaks down, for instance when a sufficiently large or persistent policy deviation leads agents to infer a regime change rather than a discretionary deviation, would be a valuable contribution in its own right, and we leave this for future work.

== Single-Instrument Identification in a Multi-Instrument Framework

The main specification treats FR007 as a sufficient statistic for the PBoC's policy stance, on the argument that all instruments, including OMOs, RRR, MLF, LPR, and formerly benchmark rates, ultimately transmit through the interbank market and are reflected in FR007 movements (@sec:why-fr007). This argument is most convincing in the post-2015 era, when the 7-day reverse repo rate became the PBoC's explicit policy anchor and FR007 responded directly to OMO rate changes. In the pre-2015 period, when the PBoC operated primarily through quantity-based tools (RRR adjustments, credit quotas) and administratively set benchmark rates, the extent to which these actions transmitted into FR007 is less clear, because FR007 may have captured liquidity conditions without fully reflecting the real-economy transmission of quantity-based easing or tightening.

One natural response is to restrict the sample to 2015–2022, where the FR007-as-policy-anchor assumption is most defensible. The subsample evidence does not allow this. The 2015–2022 IRFs are far less precise than the full-sample ones (@app:subsample-irfs): the sample has only 96 monthly observations for a 5-variable VAR with 6 lags, and the HFI rate-change instrument is weak in it (first-stage F-statistic 4.3). A counterfactual built on these IRFs gives a full-specification CPI effect close to the main result (−0.03pp, 68% band −0.08 to +0.11pp, @tab:cf-robustness), but with a weak instrument the post-2015 data can neither confirm nor rule out a change in transmission. Whether transmission genuinely weakened after 2015, for instance because of changes in the financial system or the post-2020 property downturn that impaired the credit channel, cannot be settled with these data, and the main results should be read as conditional on 2002–2022 transmission.

== Information Effects and Fiscal-Monetary Coordination <sec:info-effects>

The CMW framework requires that monetary policy shocks contain no private information about fundamentals (@sec:assumptions). The CMPI-based IRFs (@app:cmpi-irfs) provide some reassurance on this point: the initial positive GDP spike that characterizes both the narrative and HFI FR007-based identifications disappears under CMPI identification, suggesting that the spike reflects an information or anticipation effect specific to FR007 movements rather than a feature of monetary transmission per se. To the extent that information effects are concentrated in the short-run response and attenuate at longer horizons, their contamination of the counterfactual may be limited because it depends primarily on the cumulative transmission profile.

A distinct but related concern arises from the institutional structure of Chinese macroeconomic policymaking. The State Council coordinates monetary and fiscal policy at the central level @DasSong2023, meaning that PBoC rate decisions are frequently bundled with fiscal measures such as stimulus packages, tax adjustments, or local government bond issuance directives. This coordination creates a third information channel beyond the Nakamura and Steinsson (2018) private-fundamentals channel and the Bauer and Swanson (2023) response-to-news channel: PBoC actions may signal a broader political commitment to stabilization that encompasses fiscal as well as monetary tools. If agents respond to this signal rather than to the rate change per se, the estimated IRFs conflate monetary transmission with the fiscal response, and the counterfactual captures the combined effect of coordinated policy rather than monetary policy in isolation. Furthermore, the response of local governments, which account for approximately 80% of total government expenditure, to central policy signals is heterogeneous and difficult to model, adding a further layer of uncertainty. Formally disentangling monetary from fiscal transmission in the Chinese institutional context, for instance by classifying PBoC actions as coordinated versus uncoordinated and testing whether IRF patterns differ across the two regimes, remains an open question for future research.

== High-Frequency Identification: Data Limitations

The HFI shock series used in the joint transmission map (@sec:hfi) relies on daily close-to-close FR007 changes, which is a coarse measurement window relative to the intraday data used in the US HFI literature. Two data limitations constrain improvement. First, PBoC policy announcements, particularly MLF operations, cluster around the 15th of each month, coinciding with NBS releases of major macroeconomic indicators. This mid-month co-timing means the daily FR007 change on announcement dates may reflect the market's joint reaction to the policy action and the macro data release rather than the policy surprise alone (@sec:hfi-limits). Addressing this contamination rigorously would require intraday (ideally hourly) IRS data on FR007, which is available only for recent years and only to interbank market participants. Second, a comprehensive economic calendar covering not only NBS macro releases but also fiscal policy announcements, institutional reforms, and other policy signals would be needed to control for non-monetary information arriving on the same dates. For earlier years in the sample, constructing such a calendar may require accessing PBoC and State Council archives directly.

== Baseline Forecast and the Post-2022 Structural Break

The BVAR baseline projects average CPI of 1.63% over 2023–2025, against a realized average of 0.18%, a persistent and substantial overprediction that is not resolved by re-estimating through 2025 (which still yields 1.10%). The baseline also over-forecasts output growth (6.05% against a realized 5.12%), but much of that error reflects the 2020–2021 rebound months in the estimation sample: with a wider window of COVID dummies, the GDP forecast falls to 4.69%, while the CPI forecast only falls to 1.42%. The CPI error is therefore both larger and more robust than the output error, which suggests that the post-2022 CPI collapse is driven by factors outside the BVAR's information set rather than by a general model failure.

Several candidate explanations merit consideration. First, the BVAR excludes labor market variables due to data quality constraints (@app:bvar-vars). If the Phillips curve relationship is operative in China, and post-COVID surveyed unemployment did rise substantially, the omission of labor market slack could account for the CPI overprediction: the model sees output recovering but cannot observe the labor market weakness that suppresses wage growth and, through it, inflation. Second, the accuracy of the output data itself is an open question. If GDP or industrial production data overstate real activity in the post-COVID period, a concern that has been raised in the broader literature on Chinese macroeconomic statistics, then the BVAR's inflation forecast is conditioned on an output path that is more favorable than reality, producing an upward-biased CPI projection. Third, and more fundamentally, the post-2022 period may represent a breakdown in the monetary transmission mechanism that the BVAR is designed to capture. Under the financing-through-money-creation view, broad money growth translates into inflation only to the extent that it finances new lending to productive real economic activity. In the post-COVID environment, successive reductions in policy rates and reserve requirements did not translate into proportionate increases in credit to the real economy, because household and corporate loan demand was depressed by the property downturn and balance-sheet repair, meaning that the quantity-side transmission channel on which the BVAR's M2 variable is predicated was substantially impaired. The BVAR, estimated on a sample in which rate cuts reliably generated credit expansion and inflationary pressure, projects CPI on the basis of a transmission mechanism that may no longer have been operative after 2022.

These considerations do not invalidate the counterfactual but they qualify the interpretation of its CPI paths. The counterfactual is constructed relative to the BVAR baseline and inherits whatever misspecification the baseline contains. This is why we report policy-induced effects relative to the baseline and compare them with the gap between the target and baseline CPI, rather than comparing counterfactual CPI levels with realized inflation (@sec:puzzle-diagnostics, @sec:cf-discussion).

== Extensions <sec:extensions>

Six extensions follow directly from these limitations.
+ *A realized-anchored counterfactual.* Re-solving the loss with realized paths in place of the BVAR baseline gives the conditional, ex-post counterfactual in the sense of MW2023. It keeps the non-policy shocks that actually hit the economy, at the cost of assuming that the PBoC foresaw them, and would answer directly whether realized policy was too loose or too tight given realized conditions.
+ *More policy paths and later forecast dates.* Structural models disciplined by the two sets of IRFs, as in CMW2026, would extend the space of rate paths beyond two shapes, and re-solving as forecasts are revised would give their historical-evolution counterfactual.
+ *The source of the price puzzle.* MANR attribute the puzzle to the weight of housing-related costs in the CPI. Two further mechanisms are worth testing. A tightening may raise rents by pushing households from buying toward renting; the CPI rent sub-item would show this. Or, if owner-occupied housing is measured by a cost method that includes mortgage interest, the residence index should show a January repricing step after 2020, when floating-rate mortgages became linked to the LPR. Distinguishing these requires documentation of how the NBS measures owner-occupied housing over 2003–2025 (rental equivalence or a cost method), which is not published. A weight-free check is to re-estimate the IRFs with consumer-goods CPI, which excludes housing services.
+ *COVID-era observations.* Instead of monthly dummies, the volatility of the residuals during the pandemic months could be estimated, following #cite(<LenzaPrimiceri2022>, form: "prose"), which downweights those months without discarding them.
+ *Output measure.* Monthly GDP is interpolated from quarterly data (@app:monthly-gdp). Replacing it with industrial value added, an observed monthly series, in both the baseline BVAR and the loss function would show whether the results depend on the interpolation.
+ *Post-2015 transmission.* A longer post-2015 sample, or intraday data that strengthen the HFI instrument, would allow the counterfactual to be based on transmission in the current operating framework.

= Conclusion <sec:conclusion>

This paper asks how much of the gap between Chinese inflation and the Government Work Report targets during the 2023--2025 disinflationary episode interest-rate policy could have closed, had the PBoC followed explicit targeting rules tied to those benchmarks. Using the sufficient-statistics approach of MW2023 and CMW2026 with empirical impulse responses, we combine a BVAR baseline projection with narrative FR007 shocks and high-frequency FR007 surprises, and choose the two shocks, dated January 2023, that best approximate alternative targeting objectives.

Under a rule that reflects the PBoC's multiple objectives, rate policy would have raised average 2023--2025 CPI by about 0.1pp (posterior median 0.10pp; 68% band −0.01 to +0.34pp), against a 1.1pp gap between the target and the baseline forecast. The posterior probability of closing even half of that gap is about 0.05. Narrower rules raise CPI by more only with shocks far outside historical experience. When the price puzzle is removed from the impulse responses, no rule closes half of the gap, even at the 95th percentile of the posterior. These magnitudes are conditional on pre-2023 transmission, since the post-2015 data are too short to estimate it precisely. They are also measured against a baseline that already overpredicts realized inflation by about 1.4pp, so the shortfall relative to realized inflation is larger still.

Taken together, these results point to the limited reach of the interest-rate channel rather than to the size of the easing. Future work should therefore ask less whether larger rate cuts could have matched the GWR target, and more why the mapping from interest rates to consumer prices in China is so weak, and in the short run perverse. Natural starting points are the treatment of housing costs in the CPI and a counterfactual anchored on realized rather than forecast conditions (@sec:extensions).

#let appendix-numbering(..nums) = {
  let nums = nums.pos()
  if nums.len() == 2 {
    numbering("A", nums.at(1))
  } else if nums.len() >= 3 {
    numbering("A.1", nums.at(1), nums.at(2))
  }
}

#counter(heading).update((0,))
#heading(numbering: none)[Appendix]
#set heading(numbering: appendix-numbering)
#counter(figure.where(kind: image)).update(0)
#counter(figure.where(kind: table)).update(0)
#set figure(numbering: n => numbering("A.1", 1, n))

== Data Construction

=== Monthly GDP via Stock-Watson Distribution <app:monthly-gdp>

Quarterly real GDP is the only available frequency from the NBS, but quarterly data produces unreliable narrative shock identification. CXZ (2025), who use quarterly frequency, obtain GDP responses exceeding 2% to a one-standard-deviation policy shock, far outside the plausible range. MANR (2026) use monthly data estimated by the New York Fed (Groen, 2020), which employs a dynamic factor model on dozens of indicator series. However, that series ends around 2020 and is therefore not suitable for our 2023-2025 counterfactual window.

We adopt the #cite(<StockWatson2010>, form: "prose") distribution method, which allocates quarterly GDP to months using the adding-up identity $Q_T = q_(3T-2) + q_(3T-1) + q_(3T)$ and monthly indicator series that track the expenditure components. The method fits a state-space model with a Kalman smoother, ensuring that the monthly estimates sum exactly to the quarterly total reported by the NBS.

_Monthly indicators used for distribution:_

#[
  #set par(justify: false, first-line-indent: 0em, leading: 0.6em)
#table(
  columns: (1.1fr, 1.8fr, 2.1fr, 0.6fr),
  align: (left, left, left, left),
  table.header(
    [*Component*],
    [*Series*],
    [*Notes*],
    [*Source*]
  ),
  [Consumption],
  [Total retail sales of consumer goods (社会消费品零售总额)],
  [Absolute value],
  [NBS],
  [Investment],
  [Urban fixed asset investment (城镇固定资产投资)],
  [Backward-extended using overall FAI growth rate for pre-availability period. May partially capture off-budget local investment missing from the fiscal expenditure series below.],
  [NBS],
  [Government spending],
  [National government fiscal expenditure, central and local (国家财政支出，不含债务还本)],
  [On-budget spending only; excludes off-budget spending, notably through local government financing vehicles],
  [NBS],
  [Net exports],
  [Merchandise trade balance (exports − imports)],
  [Recorded in USD; converted to CNY using monthly average CNY/USD spot rate from daily Wind data],
  [NBS],
  [Deflator],
  [Monthly CPI index],
  [Used to deflate constructed nominal monthly GDP to real terms],
  [NBS]
)
]

The implementation proceeds in six steps. First, all inputs are seasonally adjusted, because the Stock--Watson distribution is applied to seasonally adjusted series. Quarterly GDP is adjusted with quarter-specific factors from a centered four-quarter moving-average decomposition; monthly indicators are adjusted with month-specific factors from centered twelve-month moving averages, using an additive correction for series that can take negative values, such as the trade balance.

Second, the quarterly GDP series is decomposed into a smooth trend and a detrended component. Let $Q_T$ denote quarterly GDP and let $s_t$ be a smooth monthly trend obtained by cubic-spline interpolation of log quarterly GDP. The corresponding quarterly trend is

$ S_T = s_(3T - 2) + s_(3T - 1) + s_(3T), $

so the detrended quarterly series is $tilde(Q)_T = Q_T / S_T$. Each monthly indicator is detrended analogously by dividing it by its own smooth monthly trend.

Third, detrended monthly GDP is modeled as

$ tilde(q)_t = mu_t + u_t, quad mu_t = beta_0 + beta' x_t, quad u_t = rho u_(t - 1) + epsilon_t, $

where $x_t$ collects the detrended monthly indicators. The quarterly observation equation imposes the adding-up restriction. At the end of quarter $T$,

$ tilde(Q)_T = sum_(j = 0)^2 w_(T, j) tilde(q)_(3T - j), quad
  w_(T, j) = s_(3T - j) / S_T, $

so quarterly GDP is the trend-weighted sum of the three latent monthly observations within the quarter.

Fourth, the parameters $(beta, rho, sigma_epsilon)$ are estimated by Gaussian maximum likelihood. In the code, $rho$ is transformed to remain in $(-1, 1)$ and $sigma_epsilon$ is exponentiated to remain positive; optimization is performed on the unconstrained parameters.

Fifth, conditional on the estimated parameters, a Kalman filter updates the three latent monthly states whenever a quarter-end GDP observation becomes available, and a Rauch--Tung--Striebel smoother recovers the full monthly path using both past and future quarterly information.

Finally, the estimated seasonally adjusted monthly path is multiplied back by the quarterly seasonal factors and then rescaled within each quarter so that

$ q_(3T - 2) + q_(3T - 1) + q_(3T) = Q_T $

holds exactly for the original NBS quarterly GDP series. The reported monthly GDP growth series is then computed as the year-on-year percentage change in the distributed monthly level.

As an accounting check, the distributed monthly series aggregates exactly back to the official quarterly GDP series. Over 2002–2025, the quarterly sum of the constructed monthly series has correlation 1.000 with reported NBS quarterly real GDP, while the level RMSE is $2.43 times 10^(-11)$ and the corresponding RMSE for quarterly year-on-year growth is $1.61 times 10^(-14)$ percentage points, both numerically indistinguishable from zero. These statistics verify the temporal-aggregation constraint rather than independently validating the within-quarter monthly path; the substantive robustness question is therefore whether results are sensitive to the chosen monthly indicator set or to replacing the constructed GDP proxy with an alternative monthly output measure.

To assess how strongly the inferred monthly allocation depends on each indicator block, we re-estimate the distribution model for all 16 subsets of the four monthly indicators and compute each block's Shapley contribution to the absolute deviation from a no-indicator benchmark path. @fig:gdp-indicator-shapley shows that consumption accounts for 69.0% of the information used to shape the within-quarter path, investment for 22.8%, government spending for 6.7%, and net exports for 1.5%. These shares describe the indicators' contribution to monthly timing, not their shares in expenditure-side GDP.

#figure(
  image("outputs/diagnostics/gdp_indicator_shapley_contributions.svg", width: 82%),
  caption: [Indicator contributions to the inferred within-quarter monthly GDP allocation.],
) <fig:gdp-indicator-shapley>

=== BVAR Variable Definitions <app:bvar-vars>

The 7-variable BVAR is estimated at monthly frequency with the following variable ordering:

$ y_t = (g_t, "IP"_t, pi_t, i_t, m_t, e_t, y_t^("US"))' $

#table(
  columns: 4,
  align: (left, left, left, left),
  table.header(
    [*Symbol*],
    [*Variable*],
    [*Transformation*],
    [*Source*]
  ),
  [$g_t$],
  [Real GDP],
  [YoY growth (%)],
  [Constructed via Stock-Watson (@app:monthly-gdp)],
  [$"IP"_t$],
  [Industrial Value Added (above designated scale)],
  [YoY growth (%)],
  [NBS],
  [$pi_t$],
  [CPI],
  [YoY (%)],
  [NBS],
  [$i_t$],
  [FR007 (7-day interbank repo rate)],
  [Level (%)],
  [Wind],
  [$m_t$],
  [M2 money supply],
  [YoY growth (%)],
  [PBoC],
  [$e_t$],
  [RMB Real Broad Effective Exchange Rate],
  [YoY change (%)],
  [BIS],
  [$y_t^("US")$],
  [US Industrial Production],
  [YoY growth (%)],
  [FRED]
)

_Variable selection rationale._

_GDP and IVA both included._ GDP enters as the primary output measure for the counterfactual loss function; IVA enters as an independent monthly indicator of real activity that does not rely on the Stock-Watson construction. This is not double-counting because IVA is an NBS-reported series, while monthly GDP is a constructed proxy from expenditure components.

_Consumption, FAI, net exports excluded from BVAR._ These expenditure components are already embedded in the monthly GDP construction. Including them separately would create mechanical correlation between the GDP proxy and its own inputs.

_Labor market variables excluded._ The registered unemployment rate (城镇登记失业率) is notoriously smoothed and barely moved during the 2008–09 global financial crisis. The surveyed unemployment rate (城镇调查失业率) is available only from 2018. Other labor market indicators lack sufficient sample length. CMW (2026) include labor market variables in their US specification; these are simply not available for China at comparable quality.

_US Industrial Production._ Controls for the external demand environment. Preferred over a US output gap measure because it is directly observable, captures manufacturing-cycle spillovers to Chinese exports, and is standard in the China VAR literature.

_M2._ Enters as an endogenous propagation channel capturing the quantity dimension of Chinese monetary policy, which was the dominant transmission mechanism in the pre-2015 era of interest rate repression.

_BIS Real Effective Exchange Rate._ Preferred over the CFETS nominal effective rate because (i) BIS REER is available for the full 2002–2025 sample, (ii) it adjusts for inflation differentials, and (iii) CFETS index weights are only available from 2016.

_Year-on-year transformations._ Standard for monthly China macro work. Period-on-period rates would be better suited for structural papers isolating policy reaction timing but create inconsistency issues with the BVAR setup.

=== Government Work Report Targets <app:gwr-targets>

The GWR CPI and GDP growth targets define the counterfactual benchmarks ($pi^*_t$, $g^*_t$). Targets step in March at each NPC announcement, not January. When the GWR states a range (e.g., "7–7.5%"), we take the midpoint. When no new target is announced, including the 2020 GDP case, the previously operative target value is carried forward so the benchmark series remains continuous.

#figure(
  image("outputs/figures/quarterly_real_gdp_growth_vs_target.png", width: 84%),
  caption: [Official quarterly real GDP growth and the Government Work Report GDP growth target. The annual target is shown as a step series and takes effect from the March NPC announcement month.],
) <fig:gdp-target-series>

#figure(
  image("outputs/figures/monthly_cpi_vs_target.png", width: 84%),
  caption: [Monthly CPI inflation and the Government Work Report CPI target. The annual target is shown as a step series and takes effect from the March NPC announcement month.],
) <fig:cpi-target-series>

For the narrative policy rule (@sec:narrative-spec), the exchange rate gap uses only the CNY/USD bilateral rate rather than the full CFETS basket, because (i) the USD rate is unambiguously the most important reference point for PBoC FX policy and (ii) CFETS basket weights are available only from 2016.

=== CMPI Reconstruction <app:cmpi-reconstruction>

The Composite Monetary Policy Indicator of #cite(<MirandaAgrippinoNenovaRey2026>, form: "prose") aggregates deviations from trend across the PBoC's full instrument toolkit into a single index. We reconstruct the CMPI series from 2002 to 2025 using the 13 instrument categories documented in MANR Table A.1 (sourced from CMPI.xlsx via Wind). Because several categories contain multiple maturities or subtypes, the extracted panel contains 37 underlying monthly series. @tab:cmpi-instruments-1–@tab:cmpi-instruments-3 report the English instrument names, the number of available monthly observations, and the observed sample span in the extracted CMPI panel.

#figure(
  table(
    columns: (2.2fr, 1.8fr, 0.7fr, 1.1fr),
    align: (left, left, center, center),
    table.header(
      [*Category*],
      [*Instrument*],
      [*Months*],
      [*Observed span*],
    ),
    [Repo rates], [14-day repo], [305], [2000-08–2025-12],
    [Repo rates], [21-day repo], [228], [2007-01–2025-12],
    [Repo rates], [28-day repo], [302], [2000-11–2025-12],
    [Repo rates], [91-day repo], [305], [2000-08–2025-12],
    [Repo rates], [182-day repo], [305], [2000-08–2025-12],
    [Repo rates], [364-day repo], [282], [2002-07–2025-12],
    [Reverse repo rates], [7-day reverse repo], [312], [2000-01–2025-12],
    [Reverse repo rates], [14-day reverse repo], [312], [2000-01–2025-12],
    [Reverse repo rates], [21-day reverse repo], [251], [2005-02–2025-12],
    [Reverse repo rates], [28-day reverse repo], [312], [2000-01–2025-12],
    [Reverse repo rates], [91-day reverse repo], [312], [2000-01–2025-12],
    [Treasury cash rates], [3-month Treasury cash], [229], [2006-12–2025-12],
    [Treasury cash rates], [6-month Treasury cash], [225], [2007-04–2025-12],
    [Treasury cash rates], [9-month Treasury cash], [190], [2010-03–2025-12],
  ),
  caption: [CMPI instrument panel, part 1: open-market and Treasury-cash instruments. “Months” denotes non-missing monthly observations in the reconstructed panel.],
) <tab:cmpi-instruments-1>

#figure(
  table(
    columns: (2.2fr, 1.8fr, 0.7fr, 1.1fr),
    align: (left, left, center, center),
    table.header(
      [*Category*],
      [*Instrument*],
      [*Months*],
      [*Observed span*],
    ),
    [Standing Lending Facility (SLF) rates], [Overnight SLF], [144], [2014-01–2025-12],
    [Standing Lending Facility (SLF) rates], [7-day SLF], [144], [2014-01–2025-12],
    [Standing Lending Facility (SLF) rates], [1-month SLF], [119], [2016-02–2025-12],
    [Short-term Liquidity Operations (SLO) rates], [SLO], [147], [2013-10–2025-12],
    [Short-term Liquidity Operations (SLO) rates], [Reverse SLO], [145], [2013-12–2025-12],
    [Central bank bill issuance rates], [3-month central bank bill], [281], [2002-08–2025-12],
    [Central bank bill issuance rates], [6-month central bank bill], [283], [2002-06–2025-12],
    [Central bank bill issuance rates], [1-year central bank bill], [282], [2002-07–2025-12],
    [Central bank bill issuance rates], [3-year central bank bill], [253], [2004-12–2025-12],
    [Benchmark time-deposit rates], [3-month benchmark time deposit], [312], [2000-01–2025-12],
    [Benchmark time-deposit rates], [1-year benchmark time deposit], [287], [2002-02–2025-12],
    [Financial institutions' deposit rates at the central bank], [Required reserves], [312], [2000-01–2025-12],
    [Financial institutions' deposit rates at the central bank], [Excess reserves], [312], [2000-01–2025-12],
  ),
  caption: [CMPI instrument panel, part 2: liquidity facilities, central bank bills, and deposit-rate instruments.],
) <tab:cmpi-instruments-2>

#figure(
  table(
    columns: (2.2fr, 1.8fr, 0.7fr, 1.1fr),
    align: (left, left, center, center),
    table.header(
      [*Category*],
      [*Instrument*],
      [*Months*],
      [*Observed span*],
    ),
    [Medium- and long-term benchmark lending rates], [1–3 year benchmark lending], [312], [2000-01–2025-12],
    [Medium- and long-term benchmark lending rates], [3–5 year benchmark lending], [312], [2000-01–2025-12],
    [Medium-term Lending Facility (MLF) rates], [3-month MLF], [136], [2014-09–2025-12],
    [Medium-term Lending Facility (MLF) rates], [6-month MLF], [127], [2015-06–2025-12],
    [Medium-term Lending Facility (MLF) rates], [1-year MLF], [119], [2016-02–2025-12],
    [Pledged Supplementary Lending (PSL) rates], [PSL], [136], [2014-09–2025-12],
    [Loan Prime Rates (LPR)], [1-year LPR], [147], [2013-10–2025-12],
    [Loan Prime Rates (LPR)], [5-year LPR], [77], [2019-08–2025-12],
    [Reserve requirement ratios (RRR)], [Large-bank RRR], [268], [2003-09–2025-12],
    [Reserve requirement ratios (RRR)], [Small-bank RRR], [268], [2003-09–2025-12],
  ),
  caption: [CMPI instrument panel, part 3: lending-rate and quantity instruments.],
) <tab:cmpi-instruments-3>

The CMPI is used only as a price-puzzle diagnostic; the main counterfactual uses the joint FR007-based narrative--HFI transmission map (@sec:narrative and @sec:hfi). The reason is that the counterfactual requires shocks on a variable with transparent economic interpretation: a one-unit FR007 shock maps to a basis-point interbank rate movement, while a one-unit CMPI shock is a weighted average across heterogeneous instruments with no direct policy interpretation.

#line(length: 100%)

#counter(figure.where(kind: image)).update(0)
#counter(figure.where(kind: table)).update(0)
#set figure(numbering: n => numbering("A.1", 2, n))

== Narrative Shock Identification: Supplementary Results

=== Policy Rule Regression Results <app:fr007-rule>

@tab:fr007-policy-rule reports the estimated coefficients from the FR007 policy rule (@sec:narrative-spec) for three samples: the full sample (2002–2022), the benchmark-rate era (2002–2015), and the FR007-corridor era (2015–2022). In the main 2002–2022 specification, the negative GDP-gap coefficient is positive and statistically significant while the positive GDP-gap coefficient is not significant at the 5% level, matching the asymmetry emphasized by MANR (2026). The same asymmetry reappears in the 2015–2022 corridor-era subsample, whereas the earlier 2002–2015 estimates are less precise.

#figure(
  table(
    columns: 4,
    align: (left, center, center, center),
    table.header(
      [*Variable*],
      [*2002–2022*],
      [*2002–2015*],
      [*2015–2022*],
    ),
    [$"FR007"_(t - 1)$], [0.778], [0.729], [0.816],
    [], [(0.040)], [(0.055)], [(0.046)],
    [], [p < 0.001], [p < 0.001], [p < 0.001],
    [$"cpi_gap"_(t - 1)$], [0.045], [0.064], [−0.018],
    [], [(0.019)], [(0.027)], [(0.029)],
    [], [p = 0.017], [p = 0.019], [p = 0.538],
    [$"gap_pos"_(t - 1)$], [−0.024], [−0.051], [−0.015],
    [], [(0.015)], [(0.027)], [(0.012)],
    [], [p = 0.098], [p = 0.064], [p = 0.216],
    [$"gap_neg"_(t - 1)$], [0.051], [0.156], [0.025],
    [], [(0.019)], [(0.114)], [(0.011)],
    [], [p = 0.009], [p = 0.173], [p = 0.030],
    [$"fx_gap"_(t - 1)$], [8.988], [61.057], [−3.222],
    [], [(21.498)], [(56.012)], [(11.065)],
    [], [p = 0.676], [p = 0.277], [p = 0.772],
    [*Observations*], [252], [168], [96],
    [$R^2$], [0.718], [0.707], [0.829],
    [*Adjusted* $R^2$], [0.712], [0.698], [0.820],
  ),
  caption: [FR007 policy-rule regressions. Standard errors are reported in parentheses; p-values appear beneath each coefficient block.]
) <tab:fr007-policy-rule>

=== FR007 Responses to Pre-2015 Policy Actions

@tab:fr007-pre2015-policy-response reports the monthly response of FR007 in months with pre-2015 policy adjustments, supporting the use of FR007 as a market-based policy indicator even before the reverse-repo era.

#figure(
  table(
    columns: 5,
    align: (left, center, center, center, center),
    table.header(
      [*Policy action*],
      [*Event months*],
      [*Corr. with Δ FR007*],
      [*Expected sign*],
      [*Non-event mean*],
    ),
    [RRR adjustments],
    [36],
    [$0.371$],
    [66.7%],
    [$-0.030$],
    [Benchmark rate adjustments],
    [22],
    [$0.171$],
    [54.5%],
    [$0.016$],
  ),
  caption: [Monthly FR007 response in pre-2015 policy-adjustment months, 2002–2014.]
) <tab:fr007-pre2015-policy-response>

=== Subsample IRF Comparison <app:subsample-irfs>

@fig:narrative-irfs-seg-2002-2015 and @fig:narrative-irfs-seg-2015-2022 report narrative-shock IRFs estimated on the 2002–2015 and 2015–2022 subsamples. The earlier window corresponds to the benchmark-rate era; the later window isolates the FR007-corridor era before the counterfactual begins. The later estimates are somewhat noisier, especially at longer horizons, but they provide the more relevant recent-regime comparison.

#figure(
  image("outputs/diagnostics/seg_2002_2015/irf_bvar_iv_svar.png", width: 92%),
  caption: [Narrative-shock impulse responses, 2002–2015 subsample.],
) <fig:narrative-irfs-seg-2002-2015>

#figure(
  image("outputs/diagnostics/seg_2015_2022/irf_bvar_iv_svar.png", width: 92%),
  caption: [Narrative-shock impulse responses, 2015–2022 subsample.],
) <fig:narrative-irfs-seg-2015-2022>

=== Sign Asymmetry <app:narr-signsplit>

@fig:narrative-signsplit-pos and @fig:narrative-signsplit-neg present IRFs estimated separately for positive (contractionary) and negative (expansionary) narrative shocks. The expansionary responses are normalized to a 1pp _decline_ in FR007, so symmetry means that the two panels are mirror images. They approximately are, including the short-run CPI response: CPI rises by about 0.37pp after a tightening and falls by about 0.25pp after an easing. This is consistent with the linearity assumption maintained by the CMW framework (@sec:assumptions), although a formal Wald-type test would be required to confirm it. The shock sequence here is identified via the first-difference policy rule (without the lagged rate term).

#figure(
  image("outputs/diagnostics/2025/rr_irf_dfr007_nolag_contractionary_pos_stability_filtered_fx_current.png", width: 92%),
  caption: [Narrative sign-split IRFs: contractionary shocks (positive $Delta$FR007 residual, normalised to $+1$ pp). Full sample 2002–2025. Bands are 68% and 90% posterior credible sets.],
) <fig:narrative-signsplit-pos>

#figure(
  image("outputs/diagnostics/2025/rr_irf_dfr007_nolag_expansionary_neg_stability_filtered_fx_current.png", width: 92%),
  caption: [Narrative sign-split IRFs: expansionary shocks (negative $Delta$FR007 residual, normalized to a 1pp decline in FR007). Full sample 2002–2025.],
) <fig:narrative-signsplit-neg>

#line(length: 100%)

#counter(figure.where(kind: image)).update(0)
#counter(figure.where(kind: table)).update(0)
#set figure(numbering: n => numbering("A.1", 3, n))

== HFI Shock Identification: Supplementary Results

=== Rate-Change-Only vs. All-Announcement Shocks

@fig:hfi-irf-comparison compares IRFs using the rate-change-only HFI series against the all-announcement series (which includes dates where the PBoC confirmed no change). The two series give similar medium-run responses with similar credible bands. The rate-change-only series yields a smaller short-run CPI increase (peak about 0.5pp against 0.7pp) and a deeper output trough. It also avoids the no-change dates, on which the close-to-close FR007 movement reflects liquidity conditions rather than policy surprises. This motivates our choice of the rate-change-only series as the preferred HFI input to the joint transmission map.

#figure(
  image("outputs/main_results/2022/irf_hfi_comparison.png", width: 92%),
  caption: [IRFs to a 1pp FR007 shock identified with the rate-change-only HFI series and with the all-announcement HFI series, BVAR estimated through 2022.],
) <fig:hfi-irf-comparison>

=== Policy-Event / Macro-Release Overlap

The Wind economic calendar files available for this project contain usable Chinese macro-release observations only from January 25, 2007 onward, so this exercise is descriptive rather than a full-sample correction. @tab:hfi-policy-macro-overlap compares same-day overlap rates for the broad all-announcement series and the preferred rate-change-only series.

#figure(
  table(
    columns: 4,
    align: (left, center, center, center),
    table.header(
      [*Policy-event definition*],
      [*Calendar-covered dates*],
      [*Same-day overlaps*],
      [*Overlap share*],
    ),
    [All policy announcements], [3,714], [327], [8.8%],
    [Rate-change-only announcements], [167], [14], [8.4%],
  ),
  caption: [Same-day overlap between PBoC policy-event dates and major Chinese macro releases among calendar-covered observations from January 25, 2007 onward. Major releases include CPI, PPI, industrial value added, retail sales, fixed-asset investment, and GDP.],
) <tab:hfi-policy-macro-overlap>

=== HFI Subsample Comparison

@fig:hfi-irfs-seg-2002-2015 and @fig:hfi-irfs-seg-2015-2022 report HFI-based IRFs for the same two windows. As with the narrative identification, the post-2015 estimates are noisier than the longer early-sample estimates; moreover, the rate-change-only first stage is weak in the shorter recent window, so this evidence is suggestive rather than decisive. The comparison is still useful because it shows how much of the full-sample HFI pattern survives when attention is restricted to the modern operating framework.

#figure(
  image("outputs/diagnostics/seg_2002_2015/irf_hfi_shock_policy_change.png", width: 92%),
  caption: [Rate-change-only HFI impulse responses, 2002–2015 subsample.],
) <fig:hfi-irfs-seg-2002-2015>

#figure(
  image("outputs/diagnostics/seg_2015_2022/irf_hfi_shock_policy_change.png", width: 92%),
  caption: [Rate-change-only HFI impulse responses, 2015–2022 subsample.],
) <fig:hfi-irfs-seg-2015-2022>

=== HFI Sign Asymmetry

@fig:hfi-signsplit-pos and @fig:hfi-signsplit-neg present rate-change-only HFI IRFs estimated separately for positive (contractionary) and negative (expansionary) shocks. The expansionary responses are normalized to a 1pp decline in FR007. The results are noisier than the narrative sign-split exercise (@app:narr-signsplit), because splitting the sample roughly halves the effective instrument variation. GDP responds approximately symmetrically. CPI does not: tightening produces the short-run price puzzle, while after an easing the median CPI response stays close to zero, within wide bands. The initial REER depreciation after an easing is also larger than the appreciation after a tightening.

#figure(
  image("outputs/diagnostics/2025/irf_hfi_ratechange_signsplit_contractionary.png", width: 92%),
  caption: [HFI sign-split IRFs: contractionary shocks (positive rate-change-only HFI, normalised to $+1$ pp FR007). Full sample 2002–2025. Bands are 68% posterior credible sets.],
) <fig:hfi-signsplit-pos>

#figure(
  image("outputs/diagnostics/2025/irf_hfi_ratechange_signsplit_expansionary.png", width: 92%),
  caption: [HFI sign-split IRFs: expansionary shocks (negative rate-change-only HFI, normalized to a 1pp decline in FR007). Full sample 2002–2025. Bands are 68% posterior credible sets.],
) <fig:hfi-signsplit-neg>

=== HFI Shock Series

@fig:hfi-policy-change-shocks (@sec:hfi) plots the monthly-aggregated rate-change-only HFI shock series over 2002–2025. Major episodes, including the 2008 easing, 2010–11 tightening, 2015 easing, and 2022–2024 easing, are visible as clusters of same-sign shocks.

#line(length: 100%)

#counter(figure.where(kind: image)).update(0)
#counter(figure.where(kind: table)).update(0)
#set figure(numbering: n => numbering("A.1", 4, n))

== CMPI-Based Identification: Supplementary Results

=== CMPI Policy Rule Regression

@tab:cmpi-policy-rule reports the estimated coefficients from the CMPI policy rule (replacing FR007 with CMPI as the dependent variable). The regression is reported for three samples as in @app:fr007-rule. Inflation enters with a positive and significant coefficient in the 2002–2022 sample, while the output-gap and exchange-rate terms are not significant in any sample.

#figure(
  table(
    columns: 4,
    align: (left, center, center, center),
    table.header([*Variable*], [*2002–2022*], [*2002–2015*], [*2015–2022*]),
    [$"CMPI"_(t - 1)$], [0.719], [0.690], [0.756],
    [], [(0.045)], [(0.059)], [(0.070)],
    [], [p < 0.001], [p < 0.001], [p < 0.001],
    [$"cpi_gap"_(t - 1)$], [0.026], [0.028], [0.009],
    [], [(0.011)], [(0.015)], [(0.017)],
    [], [p = 0.023], [p = 0.074], [p = 0.595],
    [$"gap_pos"_(t - 1)$], [0.008], [0.013], [0.004],
    [], [(0.008)], [(0.014)], [(0.007)],
    [], [p = 0.320], [p = 0.363], [p = 0.514],
    [$"gap_neg"_(t - 1)$], [0.014], [0.110], [0.010],
    [], [(0.011)], [(0.073)], [(0.006)],
    [], [p = 0.220], [p = 0.134], [p = 0.141],
    [$"fx_gap"_(t - 1)$], [4.227], [8.562], [1.634],
    [], [(13.103)], [(34.333)], [(6.324)],
    [], [p = 0.747], [p = 0.803], [p = 0.797],
  ),
  caption: [CMPI policy-rule regressions. Standard errors are reported in parentheses; p-values appear beneath each coefficient block.],
) <tab:cmpi-policy-rule>

=== CMPI Shock Series

@fig:cmpi-vs-fr007-narrative-shocks plots the CMPI narrative shock series alongside the FR007 narrative shock series for comparison. The two series are only weakly positively correlated, reflecting the CMPI's inclusion of non-rate instruments.

#figure(
  image("outputs/figures/cmpi_vs_fr007_narrative_shock_series.png", width: 92%),
  caption: [Narrative monetary policy shock series identified on FR007 and on the CMPI, 2002–2025.],
) <fig:cmpi-vs-fr007-narrative-shocks>

=== CMPI IRFs <app:cmpi-irfs>

@fig:cmpi-irfs reports IRFs to a one-unit CMPI shock for the 2002–2022 sample. The key differences from the FR007-based IRFs (@sec:irf-narrative) are:

- _GDP:_ No initial positive spike; slightly negative in the first period, reaching a trough of approximately −1.5pp around the eighth month before recovering. The absence of the initial spike is consistent with the CMPI capturing non-rate instruments that do not generate the same information-effect or monthly-frequency GDP-hike dynamics.
- _CPI:_ A much smaller initial increase (peak ~0.2pp), crossing zero by the fifth month and reaching a trough of about −0.9pp around the fourteenth month. The price puzzle is therefore substantially reduced when the policy indicator also captures non-rate instruments (RRR, structural tools).
- _FR007:_ Very wide credible bands, which is expected because FR007 is only one of the instruments entering the CMPI, and a composite shock need not move the interbank rate consistently.
- _REER:_ Appreciates to approximately 2pp around the eighth month, qualitatively similar to the FR007-based response.
- _IP:_ Starts negative, reaches a trough of approximately −3pp around the eighth month, roughly triple the FR007-based IP response. This amplification may reflect the CMPI's inclusion of RRR changes, which directly affect bank lending capacity and thus investment-heavy industrial output.

The overall pattern suggests that accounting for the full instrument toolkit produces more conventional-looking IRFs, particularly for CPI. The equal-weight assumption remains a caveat (@sec:cmpi-critique).

#figure(
  image("outputs/main_results/2022/irf_bvar_iv_svar_cmpi.png", width: 92%),
  caption: [Impulse responses to a one-unit contractionary CMPI shock, BVAR estimated through 2022.],
) <fig:cmpi-irfs>

=== CMPI Sign Asymmetry

@fig:cmpi-signsplit-pos and @fig:cmpi-signsplit-neg present CMPI-based IRFs estimated separately for contractionary and expansionary shocks. The BVAR here includes both CMPI and FR007 as endogenous variables (six variables total), and the instrument is the CMPI policy-rule residual. The expansionary responses are normalized to a one-unit decline in the CMPI. As with the HFI sign-split, splitting the sample approximately halves the effective instrument variation and widens the credible sets. The two panels are close to mirror images: CPI falls by about 0.9pp around the one-year horizon after a tightening and rises by about 0.8pp after an easing, and GDP, the REER and industrial production respond symmetrically as well.

#figure(
  image("outputs/diagnostics/2025/irf_bvar_iv_svar_signsplit_contractionary_cmpi.png", width: 92%),
  caption: [CMPI sign-split IRFs: contractionary shocks (positive CMPI narrative residual, normalised to $+1$ CMPI unit). Full sample 2002–2025. Bands are 68% posterior credible sets.],
) <fig:cmpi-signsplit-pos>

#figure(
  image("outputs/diagnostics/2025/irf_bvar_iv_svar_signsplit_expansionary_cmpi.png", width: 92%),
  caption: [CMPI sign-split IRFs: expansionary shocks (negative CMPI narrative residual, normalized to a one-unit decline in the CMPI). Full sample 2002–2025.],
) <fig:cmpi-signsplit-neg>

#line(length: 100%)

#counter(figure.where(kind: image)).update(0)
#counter(figure.where(kind: table)).update(0)
#set figure(numbering: n => numbering("A.1", 5, n))

== Baseline Forecast Diagnostics

=== BVAR Residuals and Forecast Decay

@fig:bvar-residuals-2022 plots the BVAR residuals for each equation over the estimation sample. @fig:bvar-wold-decay-2022 plots the forecast root mean squared error as a function of forecast horizon (1 to 36 months) for each variable, illustrating the rate at which forecast precision deteriorates.

#figure(
  image("outputs/diagnostics/2022/bvar_residuals.png", width: 100%),
  caption: [BVAR residuals for each equation over the estimation sample (2002–2022). Each panel shows the posterior mean residual series for one variable; shaded band is the 68% posterior interval.],
) <fig:bvar-residuals-2022>

#figure(
  image("outputs/diagnostics/2022/bvar_wold_decay.png", width: 100%),
  caption: [Forecast RMSE by horizon (1–36 months) for each BVAR variable, 2022-sample estimation. Each panel reports the root mean squared forecast error from the Wold decomposition as the horizon extends, illustrating the rate at which predictability decays.],
) <fig:bvar-wold-decay-2022>

#counter(figure.where(kind: image)).update(0)
#counter(figure.where(kind: table)).update(0)
#set figure(numbering: n => numbering("A.1", 6, n))

== Counterfactual: Supplementary Results

=== Summary Tables: 2025 Sample and Robustness Variants <app:cf-tables>

#include "outputs/main_results/tables/cf_summary_s2025.typ"

#include "outputs/main_results/tables/cf_robustness_s2022.typ"

=== Full-Sample Estimation (2025 Sample)

See @fig:cf-scenario-2025 in @sec:full-sample. For reference, @fig:cf-cmpi-2025 additionally reports the CMPI-based counterfactual using the 2025-sample BVAR.

#figure(
  image("outputs/main_results/2025/cnfctl_cmpi_scenario_2023_s2025.png", width: 100%),
  caption: [CMPI-based counterfactual paths under all three targeting specifications, BVAR estimated through 2025. Shaded band: 68% posterior interval. Dashed: BVAR baseline forecast. Dotted red: GWR target.],
) <fig:cf-cmpi-2025>

#figure(
  image("outputs/diagnostics/2025/bvar_gdp_forecast.png", width: 100%),
  caption: [BVAR out-of-sample GDP forecast, 2025-sample estimation. Shaded band: 68% posterior interval. The 2025-sample BVAR incorporates the post-2022 easing cycle, bringing the baseline GDP forecast closer to the realized path relative to the 2022-sample specification.],
) <fig:bvar-gdp-forecast-2025>

#figure(
  image("outputs/diagnostics/2025/cpi_forecast_vs_actual_until_2026.png", width: 100%),
  caption: [BVAR CPI forecast vs. realized values, 2025 estimation sample. Even after incorporating observations through 2025, the out-of-sample forecast remains above realized inflation.],
) <fig:bvar-cpi-forecast-2025>

=== Price-Puzzle Diagnostics <app:cf-puzzle>

@fig:cf-puzzle-diagnostics compares, for each targeting rule, the unrestricted counterfactual with the ease-only solution and the solution with the price puzzle removed (@sec:puzzle-diagnostics). Under CPI + GDP targeting, the unrestricted CPI gain in 2023 comes with an FR007 path well above the baseline. Under CPI-only targeting, the unrestricted and ease-only solutions coincide at the point estimate and rest on very large offsetting shocks. Under the full specification, all three CPI paths lie close to the baseline.

#figure(
  image("outputs/main_results/a4_diagnostics/2022/a4_diagnostics_s2022.png", width: 100%),
  caption: [Unrestricted, ease-only and price-puzzle-removed counterfactuals, BVAR and IRFs estimated through 2022. Rows: CPI targeting, CPI + GDP, CPI + GDP + REER. Shaded band: 68% posterior interval of the ease-only solution. Dashed: BVAR baseline forecast. Dotted red: GWR target.],
) <fig:cf-puzzle-diagnostics>

=== CMPI-Based Counterfactual <app:cf-cmpi>

@fig:cf-cmpi-2022 reports counterfactual paths computed with CMPI-identified IRFs in place of the joint FR007-based narrative–HFI transmission map, using the same loss weights, smoothing term and shock dating (a single CMPI shock in January 2023). @fig:cf-cmpi-2025 above gives the 2025-sample version. Interpretation requires caution: a unit CMPI shock does not carry the same policy meaning as a unit FR007 shock, and the weighting of instruments in the index is atheoretical. In the 2022 sample, the policy-induced CPI effect is +0.62pp under CPI-only targeting, −0.11pp under CPI + GDP, and −0.04pp under the full specification.

#figure(
  image("outputs/main_results/2022/cnfctl_cmpi_scenario_2023_s2022.png", width: 100%),
  caption: [Counterfactual paths using CMPI shocks as the transmission input (rows: CPI targeting, CPI + GDP, CPI + GDP + REER), BVAR estimated through 2022. Shaded band: 68% posterior interval. Dashed: BVAR baseline forecast. Dotted red: GWR target.],
) <fig:cf-cmpi-2022>

=== Sensitivity to Loss Function Weights <app:sensitivity-lambda>

@fig:cf-lambda-sensitivity compares the full specification ($lambda_pi = lambda_y = lambda_i = lambda_e = 1$, top row) with a more inflation-focused variant ($lambda_pi = 2$, bottom row), both on the 2022 sample. Doubling the inflation weight moderately raises the policy-induced CPI effect: the point estimate moves from +0.04pp to +0.08pp, the posterior median from +0.10pp to +0.17pp, and the probability of closing half of the CPI gap from 0.05 to 0.09 (@tab:cf-robustness). The rate path is similar in both cases, a modest front-loaded tightening, because the output objective still calls for it. The main conclusion is therefore not sensitive to the inflation weight within this range.

#figure(
  image("outputs/main_results/2022/cnfctl_scenario_compare_focus_2023_s2022.png", width: 100%),
  caption: [Sensitivity to inflation weight: full specification ($lambda_pi = lambda_y = lambda_i = lambda_e = 1$, top) vs.\ more CPI-focused specification ($lambda_pi = 2$, bottom), BVAR estimated through 2022. Shaded band: 68% posterior interval. Dashed: BVAR baseline forecast. Dotted red: GWR target.],
) <fig:cf-lambda-sensitivity>

#pagebreak()

// ============================================================================
// References
// ============================================================================

#bibliography("reference.bib", title: "References", style: "chicago-author-date")
