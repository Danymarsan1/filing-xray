# filing-xray

[![CI](https://github.com/Danymarsan1/filing-xray/actions/workflows/ci.yml/badge.svg)](https://github.com/Danymarsan1/filing-xray/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live_Demo-filing--xray.vercel.app-0F172A)](https://filing-xray.vercel.app)
[![Tests](https://img.shields.io/badge/pytest-50_passed-067647)](tests/)

**Cross-company, cross-form disclosure audits of SEC filings: up to 3.74M tokens in a single SubQ Savant request, with every quote verified against raw EDGAR filings and scored by SubQ Snap 1.3.**

**Live Interactive Demo:** **[https://filing-xray.vercel.app](https://filing-xray.vercel.app)** *(zero install — explore all 5 precomputed audits, or click **Audit your ticker** to stream a live BYOK audit on any US company directly from your browser)*

![filing-xray dashboard: 3.74M-token cross-company SEC disclosure map](docs/xray-dashboard.png)

![SubQ Snap 1.3 decade risk matrix & System 1-to-2 drill-down](docs/snap-risk-matrix.png)

Built for **The Contextmaxxing Competition** by [@subquadratic](https://x.com/subquadratic) · `#BuiltWithSavant #contest`

## Judge path (2 minutes, no API key)

1. **Open a finding a regulator later acted on.** [NVDA F01 on the live demo](https://filing-xray.vercel.app/?ticker=NVDA&finding=F01): the FY2018 10-K credits crypto mining for OEM GPU growth and the FY2022 10-K says the impact cannot be estimated. The SEC's [May 2022 settled order](https://www.sec.gov/news/press-release/2022-79) concerned the same disclosure area ([details and limits](#findings-later-confirmed-by-a-regulator-or-court)).
2. **Open the largest cross-company finding.** [AI_CONTAGION F01](https://filing-xray.vercel.app/?ticker=AI_CONTAGION&finding=F01): `$329.1B` (MSFT) and `$260B` (ORCL) of uncommenced data-center leases, quoted from two filings that sit **~2.06M tokens apart** in the prompt. Click **SEC.gov ↗** on either quote to read it on sec.gov.
3. **Check how far apart the evidence is** for every finding: [table below](#how-far-apart-is-the-evidence). 46 of 61 findings are *long-context* (evidence more than 128K tokens apart and crossing companies or form types, or 500K+ apart); only 3 are local.
4. **Check retrieval and multi-turn grep can't do it:** [co-retrieval table](#1-deterministic-evidence-co-retrieval-upper-bound-no-llm-judge). 64K/128K retrievers and a 15-turn forensic grep agent put both sides of a finding in the same window for only `2–6 / 61` findings (`0 / 14` on `BIGTECH_5`).
5. **See the two-phase pre-registered SEC backtest:** [8 enforcement cases + 8 peer controls in blind point-in-time corpora](#point-in-time-sec-enforcement-backtest-pre-registered) (`5 / 8` pre-registered rule hits, `3 / 8` manual hits including NVIDIA crypto and Wells Fargo cross-sell KPI restatement 5 weeks pre-scandal, `0 / 8` peer controls), plus the [`reasoning_effort="max"` ablation](#3-reasoning-effort-ablation-low-vs-max-on-blind-sec-backtests) that recovers GE's Long-Term Care reserve warning.
6. **Audit your own US ticker:** click **Audit your ticker** on [filing-xray.vercel.app](https://filing-xray.vercel.app) with your SubQ key (streams directly from your browser to `api.subq.ai`, then verifies every quote against EDGAR), or run `python -m filing_xray audit COST --years 10`.
7. **Re-check everything offline:** `pip install -r requirements.txt && pytest -q` (50 tests, including integrity checks on every committed quote, offset, sec.gov link, span metric, backtest SHA-256 and README claim).

---

## Findings later confirmed by a regulator or court

Two showcase findings line up with public records produced independently of this tool. Neither record was in the prompt as a hint: the model was asked for open-ended cross-filing findings.

| Finding | What the filings say (verified quotes) | Independent record | Limits |
| :--- | :--- | :--- | :--- |
| **`NVDA` F01** | FY2018 10-K: OEM GeForce revenue rose *"by over 90% due primarily to strong demand for GPU products targeted for cryptocurrency mining"*. FY2022 10-K: crypto's impact cannot be estimated *"with any reasonable degree of precision"*. | [SEC settled order, May 6, 2022](https://www.sec.gov/news/press-release/2022-79) ($5.5M): NVIDIA did not disclose that crypto mining was a significant driver of FY2018 **Gaming** growth while attributing crypto demand in other business lines. | The order rests on FY2018 10-Qs, which were not in this corpus; NVIDIA settled without admitting or denying the findings. The audit surfaced the same disclosure area, not the Gaming-segment omission itself. |
| **`TSLA_PROXIES` F01** | 2018 `DEF 14A`: the CEO award was discussed by a Compensation Committee *"all of whom are independent directors"*. 2024 `DEF 14A` (Annex I) reproduces the court's finding that the proxy *"failed to disclose"* members' conflicts. | [Tornetta v. Musk, Del. Ch. Jan. 30, 2024](https://courts.delaware.gov/Opinions/Download.aspx?id=372420) | The second quote is the court's own text, reproduced in a later proxy, which is how it entered the corpus. The Delaware Supreme Court reversed the rescission remedy in Dec. 2025 without adopting a single view on liability. |

These are the only two showcase findings we link to an outside record. The other 59 are verified quotes plus a model inference that still needs a human reader (see [Limitations](#limitations)).

## Internal numerical & baseline discrepancies across filings

We also ran a targeted numerical consistency pass across our existing corpora followed by a two-stage anti-false-alarm filter (`filing_xray/empirical_studies.py`, full trace in [`docs/internal_discrepancies.json`](docs/internal_discrepancies.json)): `subq-savant-1.4` proposed 26 candidate same-period discrepancies, and programmatic quote verification plus manual `±1,800`-character raw-filing inspection rejected `21 / 26` (`80.8%`—explicit ASC 606/ASU 2023-08 recasts, preliminary ASC 805 purchase-price allocations, benign scope expansions). Four verified cross-filing discrepancies survived (`10 / 10` verified quotes):

| Discrepancy (all quotes verified on `SEC.gov`) | Earlier / Form A disclosure | Later / Form B disclosure | Span & inspection note |
| :--- | :--- | :--- | :--- |
| **Tesla Dec 31, 2020 workforce set-inclusion inversion (`10-K` vs `DEF 14A`)** | `TSLA_10-K_2021-02-08` (Item 1, offset `#47,606`): **`70,757` full-time employees** across Tesla and its subsidiaries worldwide as of **Dec 31, 2020**. | `TSLA_DEF-14A_2021-08-26` (Pay Ratio, offset `#198,657`): **`68,854` full-time, part-time, and temporary employees** across Tesla and all subsidiaries as of **Dec 31, 2020** (`-1,903`). | `~141K` tok apart. Zero Reg S-K Item 402(u) 5% non-U.S. *de minimis* exclusions were taken (only third-party agency workers excluded). In 2021 (`+831`), 2023 (`+193`) and 2024 (`+842`), the proxy superset exceeds the 10-K full-time count as $\text{FT} \subseteq \text{FT} \cup \text{PT} \cup \text{Temp}$ requires. |
| **Tesla 2025 CEO Award maximum expense ceiling vs. ASC 718 fair value** | `TSLA_DEF-14A_2025-09-17` (offsets `#314,788` & `#353,460`): *"the maximum stock-based compensation expense... that Tesla would ever recognize"* if all milestones are met is **`$79.10 billion to $87.75 billion`**. | `TSLA_DEF-14A_2026-10-19` (Summary Comp Table Note 2, offset `#151,268`): actual ASC 718 maximum grant-date fair value reported at **`$132,298,849,867`** (**`+$44.55B` / `+50.8%`**). | `~372K` tok apart. Unlike the 2018 proxy (which explicitly warned actual grant-date expense *"may be greater or lesser"*), the Sept 2025 proxy stated an unqualified ceiling before share appreciation prior to the Nov 6, 2025 vote/HSR date. |
| **Microsoft repeated unbridged upward revisions of prior-year `"Microsoft Cloud"` KPI** | `MSFT_10-K_2022-07-28` (`Note 19`, `#310,017`): FY22 Microsoft Cloud **`$91.2B`**; `MSFT_10-K_2024-07-30` (`Note 19`, `#313,561`): FY24 Microsoft Cloud **`$137.4B`**. | `MSFT_10-K_2023-07-27` (`Note 19`, `#304,154`): FY22 revised to **`$91.4B` (`+$200M`)**; `MSFT_10-K_2025-07-30` (`Note 18`, `#278,081`): FY24 revised to **`$137.7B` (`+$300M`)**. | Identical word-for-word product list and unchanged consolidated GAAP revenue (`$198,270M` FY22; `$245,122M` FY24) in both years, with no bridge explaining the `+$200M` and `+$300M` historical baseline shifts. |

## Point-in-time SEC enforcement backtest (pre-registered)

Could filing-xray have pointed at an issue **before** it became public? We picked four SEC disclosure enforcement cases and fed Savant only the filings filed before the day each issue became public, with the unchanged audit prompt and no hint of the topic. Each case has a peer control with the same cutoff. The cases, cutoffs, topic regex and scoring rule were committed **before any run** ([`data/backtest/cases.json`](data/backtest/cases.json), commit `3d84226`); the runs, the automatic score and a separate manual adjudication are committed as produced.

| Case (SEC action) | Corpus before cutoff | Pre-registered rule | Manual adjudication | Peer control (same rule) |
| :--- | :--- | :---: | :---: | :---: |
| **NVDA** crypto-mining demand ([2022, $5.5M](https://www.sec.gov/news/press-release/2022-79)), cutoff 2018-11-15 | 10 filings, `412K` tok | Hit | **Hit** | AMD: miss |
| **META** third-party data misuse ([2019, $100M](https://www.sec.gov/news/press-release/2019-140)), cutoff 2018-03-16 | 10 filings, `502K` tok | Miss | Miss | GOOGL: miss |
| **UAA** order pull-forwards ([2021, $9M](https://www.sec.gov/news/press-release/2021-78)), cutoff 2019-11-03 | 19 filings, `673K` tok | Miss | Miss | NKE: miss |
| **GE** Power estimates & LTC insurance ([2020, $200M](https://www.sec.gov/news/press-release/2020-312)), cutoff 2017-10-20 | 9 filings, `885K` tok | Hit | **Miss** (regex false positive) | HON: miss |
| **Total** | 8 blind requests, `301K–885K` tok each | **2 / 4** | **1 / 4** | **0 / 4** |

**What it shows.** On NVIDIA, from filings up to Aug 2018 only, the audit tracked crypto from the FY2018 10-K's *"over 90%"* OEM growth attribution to *"$289 million"* of OEM crypto sales and then crypto revenue *"negligible going forward"*, and separately flagged inventory purchase obligations rising from `$1.33B` to `$1.91B` over the same two quarters (`NVDA` F01, F12). That was three months before NVIDIA's Nov 2018 excess-channel-inventory disclosure. Every quote is verified against a pre-cutoff filing ([`data/backtest/runs/`](data/backtest/runs/)).

**What it does not show.** The META and Under Armour violations were facts the companies did *not* put in their filings (Facebook's 2015 knowledge of the misuse; undisclosed order pull-forwards), so a tool that only reads filings has no text to quote, and it did not find them. The GE "hit" is a false positive of our own regex (*"sale of receivables"* in the Appliances divestiture), which we report rather than re-score. The model may also know the later history from pre-training: the cutoff guarantees the evidence predates the public trigger, not that prior knowledge did not steer attention. Four cases is a small sample.

**Takeaway (Phase 1).** On `NVDA`, filings through Aug 2018 flagged the crypto surge-and-collapse alongside `+44%` inventory purchase obligations three months pre-crash; `META` and `UAA` were undisclosed off-filing conduct; `GE` was a regex false positive at `reasoning_effort="low"` (see the [`reasoning_effort="max"` ablation](#3-reasoning-effort-ablation-low-vs-max-on-blind-sec-backtests) below, where `max` recovers GE's Long-Term Care reserve warning).

### Phase 2 expansion: 4 disclosure-in-text SEC actions (separately pre-registered)

Because two Phase 1 cases involved off-filing omissions, we pre-registered a separate four-case **Phase 2** expansion ([`data/backtest/phase2_cases.json`](data/backtest/phase2_cases.json), locked in commit `49d8b72`, SHA-256 `46a42433...`) without touching Phase 1:

| Phase 2 case (SEC action) | Corpus before cutoff | Pre-registered rule | Manual adjudication | Peer control (same rule) |
| :--- | :--- | :---: | :---: | :---: |
| **WFC** retail cross-sell KPI ([2020, $500M](https://www.sec.gov/news/press-release/2020-38)), cutoff 2016-09-08 | 10 filings, `956K` tok | Hit | **Hit** (`F05`) | USB: miss |
| **MAT** Q3 2017 tax valuation allowance ([2022, $3.5M](https://www.sec.gov/news/press-release/2022-189)), cutoff 2019-08-08 | 12 filings, `677K` tok | Hit | **Hit** (`F03`) | HAS: miss |
| **KHC** procurement & impairment ([2021, $62M](https://www.sec.gov/news/press-release/2021-174)), cutoff 2019-02-21 | 11 filings, `607K` tok | Hit | **Miss** (goodwill vs. COGS rebates) | GIS: miss |
| **BA** 737 MAX post-Lion Air disclosures ([2022, $200M](https://www.sec.gov/news/press-release/2022-170)), cutoff 2019-03-10 | 11 filings, `588K` tok | Miss | Miss | LMT: miss |
| **Phase 2 total** | 8 blind requests, `571K–956K` tok each | **3 / 4** | **2 / 4** | **0 / 4** |
| **Combined (Phase 1 + Phase 2)** | **16 blind requests (`0` cutoff leaks)** | **5 / 8** | **3 / 8** (`3 / 5` in-filing) | **0 / 8** |

- **Wells Fargo (`WFC` F05, 5 weeks before the Sep 8, 2016 scandal):** Comparing Q1 2016 (`WFC_10-Q_2016-05-04`) to Q2 2016 (`WFC_10-Q_2016-08-03`), Savant caught retail household cross-sell slipping from `6.13` to `6.09` products/household in Feb 2016, followed immediately in Q2 2016 by management narrowing the household denominator to checking-account households and restating historical periods upward to `6.28–6.37` (`29/29` verified quotes; control `USB` had zero cross-sell hits).
- **Mattel (`MAT` F03) & honest boundaries (`KHC`, `BA`):** `MAT` F03 pinpointed the abrupt Q3 2017 `$561.9M` U.S. deferred-tax valuation allowance reversal (`MAT_10-Q_2017-10-26`, Note 19) later sanctioned by the SEC (control `HAS`: zero hits), though the `$109M` internal workpaper error inside that `$561.9M` charge was not visible in public prose. We downgrade `KHC` F01 (`rule_hit: true -> on_topic: false`) because it flagged thin-cushion brand impairments rather than the `$208M` supplier-rebate COGS accounting sanctioned by the SEC, and `BA`'s Feb 2019 10-K contained zero mentions of Lion Air or MCAS (the sanctioned pre-March-2019 statements were Nov 2018 press releases). Reproduce: `python -m filing_xray backtest-score --phase 2`.

---

## What it does

`filing-xray` loads a decade of official SEC EDGAR filings (`10-K`, `10-Q` and `DEF 14A` proxy statements) for a company or a multi-company cohort, sends them **uncut in one streamed request** to **SubQ Savant 1.4**, and surfaces patterns that only appear when the entire filing history sits in context simultaneously:

- **Cross-company disclosure asymmetries:** one company's footnote disclosure paired against a counterparty's or peer's (uncommenced datacenter leases, customer revenue concentration, non-cancelable purchase obligations).
- **Cross-form governance statement changes (`DEF 14A` vs `10-K`/`10-Q`):** proxy statement representations on shareholder rights, board independence, or executive pay read against financial footnotes and later bylaw changes.
- **Divergent accounting estimates across peers:** server and network equipment useful-life extensions (`3 → 6` years at MSFT/GOOGL, `5.5` years at META) alongside AMZN's subsequent `6 → 5` year reversal and NVDA's annual GPU architecture cadence.

Every finding requires verbatim evidence quotes. A local deterministic verifier (`filing_xray/verifier.py`) maps each quote to its exact character offset in the iXBRL-cleaned filing and enforces 100% numeric, currency and percentage parity. **SubQ Snap 1.3** (`/v1/systemone`) then acts as a fast System 1 scoring gate and builds a 10-year filing risk matrix.

## Why 4M tokens (and not 1M): empirical ablations & cache speed

The largest showcase (`BIGTECH_5`) packs **60 complete filings across AAPL, MSFT, GOOGL, AMZN and META (2016–2026), totalling `3,744,773` prompt tokens (`93.6%` of Savant's 4M window) in a single HTTP request.** Across our runs, streaming wall-clock latency scaled subquadratically (`715K` tok in `265s`, `1.06M` tok in `402s`, `2.48M` tok in `437s`, `3.45M` tok in `433s`, `3.74M` tok in `348s`). We ran three controlled experiments to test **1M vs. 4M context**, **prefix-cache follow-up latency**, and **`reasoning_effort="low"` vs. `"max"`**:

### 1. `1.0M` frontier window vs. `3.74M` full-decade window (`BIGTECH_5`)
Packing the 5 hyperscalers into a fair **`1.0M`-token window** (`~200K` tokens/company recent-first = `19 / 60` filings, **`991,772` actual SubQ prompt tokens**, `99.2%` of 1M; full data in [`docs/ablation_1m_vs_4m.json`](docs/ablation_1m_vs_4m.json)) truncates `41` pre-2025 filings (`2.75M` tokens). Running the identical `subq-savant-1.4` model and prompt at `991,772` tokens (`33 / 33` verified quotes, `100%`):
- **Full recovery drops to `5 / 14` (`35.7%`)** — all 5 survivors are static 2025–2026 balance-sheet snapshots (uncommenced leases, purchase obligations, OpenAI commitments, credit/residual guarantees, 2026 debt/equity raises); `4 / 14` survive only in degraded form without historical baselines, and `5 / 14` are missed completely.
- **What 1M structurally loses:** the **`$7.46B` cumulative server useful-life earnings boost** (`BIGTECH_5` F02: `MSFT +$2.7B` FY21, `META +$860M` FY22, `GOOGL +$3.9B` FY23) disappears completely (`0 / 3` quotes in 1M) because under **ASC 250**, companies quantify the dollar earnings impact of a depreciation estimate change in Note 1 *only during the year of adoption*.

### 2. Prefix-cached follow-up Q&A over `3.45M` tokens in `50.6s` (`$0.036`)
Once a multi-million-token corpus is ingested, follow-up questions reuse SubQ's cached KV prefix (`$0.01/1M` cached vs. `$0.10/1M` cold):
- On `AI_CONTAGION` (`48` filings, **`3,453,006` prompt tokens**), follow-up Q&A hit **`3,452,928 / 3,453,006` cached tokens (`99.998%`)**, returning verified multi-company citations in **`50.6s` for `$0.0362`** (`~90%` cheaper than re-reading cold). An interactive **10-query analyst session** over `BIGTECH_5` (`37.4M` effective tokens read + `462` Snap 1.3 gates) averages **`$0.024 / 1M` effective tokens**.

### 3. Reasoning-effort ablation: `low` vs. `max` on blind SEC backtests
SubQ's documentation recommends `reasoning_effort="max"` (with `max_tokens=65536`) for dense long-context reasoning, whereas our baseline runs used `low`. Holding the pre-cutoff prompt bytes strictly identical on `NVDA_CRYPTO` (`412,221` tok) and `GE_POWER_INSURANCE` (`884,660` tok) ([`docs/reasoning_effort_ablation.json`](docs/reasoning_effort_ablation.json)):
- **Quote verification remained `100.0%` across all four runs** (`108 / 108` exact quotes: `38/38` and `20/20` on `NVDA`; `22/22` and `28/28` on `GE`).
- **On `GE` (`885K` tok), `max` converted a Phase 1 false positive into a genuine SEC enforcement hit:** reasoning tokens rose `+66.1%` (`19,803 → 32,900`, `40,199` total completion tokens—requiring `max_tokens=65536`—at `+$0.0071` extra cost, `$0.1015 → $0.1086`), surfacing **`F02: Long-Term Care Reserve Deficiency Emerges in 2017`** (`GE_10-K_2017-02-24` vs. `GE_10-Q_2017-07-28`, three months before GE's Oct 2017 reset). Candidly, `max` still did not isolate the second GE enforcement leg (Power LTSA unbilled contract assets).

---

## Precomputed showcases at a glance

All five audits are precomputed and stored in `data/showcase/` (`240/240` verified quotes: `132/132` finding quotes + `108/108` Q&A citations), so you can inspect them locally or on the live demo without an API key:

| Showcase | Filings (1 Request) | Prompt Tokens | Savant Findings | Quotes Verified (Audit + Q&A) | Snap 1.3 Decisions (`$0` out) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BIGTECH_5` (`AAPL·MSFT·GOOGL·AMZN·META`) | 60 (`50× 10-K`, `10× 10-Q`) | `3,744,773` | 14 | `37/37` + `20/20` | 462 (`23.3s`) |
| `AI_CONTAGION` (`NVDA·MSFT·META·ORCL`) | 48 (`40× 10-K`, `8× 10-Q`) | `3,452,785` | 12 | `24/24` + `17/17` | 372 (`26.7s`) |
| `TSLA_PROXIES` (`10-K` + `10-Q` + `DEF 14A`) | 34 (`10× 10-K`, `10× DEF 14A`, `14× 10-Q`) | `2,479,720` | 11 | `22/22` + `22/22` | 271 (`15.4s`) |
| `TSLA` (`10-K` + `10-Q`) | 12 (`10× 10-K`, `2× 10-Q`) | `1,058,995` | 12 | `25/25` + `26/26` | 120 (`8.1s`) |
| `NVDA` (`10-K` + `10-Q`) | 12 (`10× 10-K`, `2× 10-Q`) | `715,186` | 12 | `24/24` + `23/23` | 120 (`8.4s`) |
| **Aggregate** | **166 filing passes (`106` unique)** | **`11.45M` audit tok** | **61** | **`240 / 240` (`100%`)** | **`1,345` decisions** |

### Example findings (inspectable in original filing context)

> Quotes and figures below are as produced by the pipeline and verified verbatim against the cached EDGAR filings; click **Inspect SEC context** or **SEC.gov ↗** in the dashboard to read each surrounding passage.

- **Uncommenced data-center leases disclosed outside recognized lease liabilities (`AI_CONTAGION` F01, `BIGTECH_5` F04; evidence ~2.06M and ~2.37M tokens apart).** MSFT Note 13 (`2026-07-29` 10-K) discloses `$329.1B` of additional leases, primarily datacenters, not yet commenced; ORCL Note 9 (`2026-06-22` 10-K) discloses `$260B` of uncommenced datacenter lease commitments (`$589.1B` combined outside recognized balance-sheet lease liabilities, alongside `$278.99B` at META and `$130.5B` at GOOGL).
- **Server useful-life estimates move in opposite directions across peers (`BIGTECH_5` F01, `AI_CONTAGION` F03; ~2.60M and ~1.83M tokens apart).** MSFT (`4 → 6` yrs) and META (`5.5` yrs, Jan 2025) lengthened server useful lives while AMZN reversed course (`6 → 5` yrs, Jan 2025) and NVDA shifted Data Center GPU architectures to an annual cadence.
- **Proxy statement on shareholder rights vs. a later derivative-suit threshold (`TSLA_PROXIES` F06; ~561K tokens apart, two `DEF 14A`s).** Tesla's April 2024 `DEF 14A` Special Committee report argued Texas and Delaware corporate laws were *"substantially equivalent, at least on net"*; the September 2025 `DEF 14A` Proposal Ten filing documents Texas's May 2025 statutory change and a `3%` (`~$30B`) ownership threshold for shareholder derivative suits.

### How far apart is the evidence?

The prompt is the filings concatenated in order, and the verifier knows each quote's exact character offset in its filing, so we can place every quote in the packed prompt and measure the distance between the two sides of each finding (`filing_xray/context_metrics.py`, no model involved; recompute with `python -m filing_xray annotate`). Packed positions match the API-reported prompt size to within 0–4%.

| Showcase | Findings | **Long-context** | Cross-filing | Local | Median span | Max span |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: |
| `BIGTECH_5` | 14 | **14** | 0 | 0 | `1.67M` | `3.13M` |
| `AI_CONTAGION` | 12 | **12** | 0 | 0 | `2.06M` | `2.89M` |
| `TSLA_PROXIES` | 11 | **10** | 1 | 0 | `771K` | `2.08M` |
| `TSLA` | 12 | **6** | 5 | 1 | `463K` | `978K` |
| `NVDA` | 12 | **4** | 6 | 2 | `349K` | `719K` |
| **All** | **61** | **46** | **12** | **3** | | |

- **Long-context:** the two sides are more than 128K tokens apart *and* cross companies, form types, or sit 500K+ tokens apart.
- **Cross-filing:** more than 128K apart, same company and form (for example two 10-Ks years apart). A retriever that knew which two filings to compare could find these; the hard part is knowing that.
- **Local:** both sides within 128K tokens (3 findings, e.g. `NVDA` F10, a 10-K and the next 10-Q). We show these as such instead of claiming them as long-context wins.

The dashboard shows the tier and span on every finding and has a filter for long-context findings only. Distance in the prompt is a property of placement: the strongest argument for full context is the cross-company and cross-form evidence, which the co-retrieval check below measures directly.

---

## Evaluation & RAG comparison: three complementary checks

Evaluating long-context discovery solely by having an LLM judge RAG outputs against Savant's own findings is partially circular. `filing_xray/eval_rigor.py` (`python -m filing_xray eval-rigor`, full output in `docs/rigor_eval.json`) therefore reports **three separate checks**:

![Context scaling curve](docs/rag-scaling-curve.png)

### 1. Deterministic evidence co-retrieval upper bound (no LLM judge)
For each of the 61 findings (`132` verified quotes), we check locally in Python whether the retrieved chunks actually contain **all cited evidence quotes simultaneously**—the strict prerequisite for an evidence-grounded cross-filing comparison:

| Retrieval setup (same chunking: 450 words, 60-word overlap) | Individual quotes retrieved (`/ 132`) | Complete finding evidence pairs co-retrieved (`/ 61`) |
| :--- | :---: | :---: |
| **64K Single-Query BM25** | `15 / 132` (`11.4%`) | **`2 / 61` (`3.3%`)** |
| **128K 6-Query BM25 + Reciprocal Rank Fusion (`RRF`)** | `29 / 132` (`22.0%`) | **`4 / 61` (`6.6%`)** |
| **128K 6-Query Hybrid (`BM25` + Subword/Term TF-IDF Cosine + `RRF`)** | `26 / 132` (`19.7%`) | **`3 / 61` (`4.9%`)** |
| **128K 15-Turn Agentic Grep (Round-Robin Multi-Filing)** | `32 / 132` (`24.2%`) | **`6 / 61` (`9.8%`)** |
| **Savant 1.4 Full-Corpus 1-Shot (`715K–3.74M` tokens)** | `132 / 132` (`100.0%`) | **`61 / 61` (`100.0%`)** |

On `BIGTECH_5` (60 filings, `3.74M` tok), the 15-turn grep agent co-retrieved **`0 / 14`** complete evidence pairs; across all 55 grep misses, `20` retrieved one side of the finding while per-turn budget caps evicted the peer or counter-period filing (`PARTIAL_HOP_PEER_OR_YEAR_EVICTED`), and `35` matched zero cited quotes (`ZERO_LEXICAL_MATCH_OR_CROWDED_OUT`).

### 2. External 10-event public SEC ground-truth check (independent of Savant)
We tested 10 publicly documented multi-filing SEC accounting and governance events (defined in `EXTERNAL_GROUND_TRUTH_EVENTS` in `filing_xray/eval_rigor.py`: MSFT two-step server life extension, GOOGL vs. AMZN server life divergence, META 5.5-yr life vs. NVDA annual cadence, MSFT+ORCL uncommenced leases, NVDA Arm termination charge, NVDA China foreclosure shift, TSLA Bitcoin fair-value shift, Tornetta pay rescission, Texas 3% derivative threshold, and Musk 236M pledged shares):
- **64K BM25** co-retrieved both filing anchors for **`2 / 10` (`20%`)** events.
- **128K 6-Query BM25 + RRF**, **128K Hybrid BM25 + Cosine + RRF**, and **128K 15-Turn Agentic Grep** each co-retrieved both anchors for **`3 / 10` (`30%`)** events.
- **Savant 1.4 Full-Context** surfaced **`10 / 10` (`100%`)** events in its 1-shot audit outputs.

### 3. LLM-judged end-to-end RAG recall (with caveats)
Running the exact same `subq-savant-1.4` model and audit prompt over the `64K BM25` and `128K 6-Query RRF` windows matched **`5 / 61` (`8.2%`)** findings in each tier (`0 / 11` on `TSLA_PROXIES` in both tiers; `0 / 14` at 64K and `1 / 14` at 128K on `BIGTECH_5`). *Read this third metric with care:* the reference list is Savant's full-context output, the judge is the same model, and the retrievers do not use dense neural embeddings or cross-encoder reranking.

---

## How it uses SubQ Savant 1.4 + SubQ Snap 1.3

| Step | Model / endpoint | Role |
| :--- | :--- | :--- |
| **1. Full-corpus audit** | **Savant 1.4** (`/v1/chat/completions`) | Streams up to 60 complete SEC filings (`3.74M` tokens) in one request and outputs structured cross-filing findings with verbatim quotes. |
| **2. Quote & attribution verifier** | Local (`filing_xray/verifier.py`) | Exact `O(N)` character-offset mapping, 100% numeric/currency/percentage parity guardrails, and automatic cross-filing entity attribution reconciliation. |
| **3. System 1 scoring gate** | **Snap 1.3** (`/v1/systemone`) | Evaluates each finding with contradiction probability (`noul`, `0–1`), investor materiality (`score`, `0–4`), and research desk routing (`choice`) at `$0` output cost. |
| **4. Decade risk matrix** | **Snap 1.3** (`/v1/systemone`) | Scores every complete filing across 6 risk dimensions (`score`) + defensive disclosure tone (`noul`); matrix cells link directly to related Savant findings. |
| **5. Cached corpus Q&A** | **Savant 1.4** (`/v1/chat/completions`) | Multi-turn follow-up queries reusing the cached multi-million-token prompt prefix (`$0.01/1M` cached input). |

### Snap 1.3 negative-control check
Because Snap `noul` probabilities are not formally calibrated against labeled SEC ground truth, we ran a negative-control check (`evaluate_snap_negative_controls` in `filing_xray/eval_rigor.py`) passing **18 non-contradictory cross-year passage pairs** (consistent 2018–2019 vs. 2025 accounting policies across all 8 companies: 90-day cash equivalents, straight-line building depreciation, R&D expensed as incurred, FIFO/NRV inventory) through the exact same Snap 1.3 prompt:
- **18 consistent cross-year negative controls:** median `noul` probability = **`0.027`** (mean `0.035`, range `0.007–0.124`), median materiality = **`0.30 / 4.0`**.
- **61 surfaced cross-filing findings:** median `noul` probability = **`0.988`** (mean `0.926`), median materiality = **`2.43 / 4.0`** (**Mann-Whitney `AUROC = 1.000`**).
- During development, Snap 1.3 also flagged prose-vs-citation ticker mislabels on raw LLM outputs (`noul` dropping to `0.43–0.48`), rising above `0.95` once entity attribution was reconciled to the verified filing.

---

## Limitations

- **Quote verification checks the text, not the financial conclusion.** A verified quote is guaranteed to exist in the cited SEC filing with matching numbers, but whether the cross-filing inference is analytically sound still requires a human reader. Near-verbatim matches (`6 / 132` finding quotes across page-break numbers or spelled-out numerals) are accepted only when leading/trailing anchors match, word recall is `≥ 82%`, and 100% of numeric tokens match.
- **Snap `noul` outputs are uncalibrated ranking probabilities.** Although negative controls separate cleanly (`median 0.027 vs 0.988`), treat `noul` as a relative verification signal rather than an empirical frequentist probability.
- **Retrieval baselines do not use neural dense embeddings or cross-encoder reranking.** They combine lexical BM25, 6-query decomposition, subword/term TF-IDF cosine similarity, and Reciprocal Rank Fusion up to 128K tokens.
- **Heuristic iXBRL/HTML cleanup.** `clean_sec_html` preserves inline `<ix:nonFraction>` figures and table cell boundaries, but complex multi-column financial tables remain lossier in plain text than structured XBRL facts.
- **Editorial layer.** Model headlines that implied intent (for example *"Quietly Inflated Reported Earnings"*) are replaced in the dashboard by neutral titles from `data/editorial.json`; the model's original headline is kept in the JSON (`title`) and shown on hover. Category labels are shown neutrally (*Statement conflict*, *Risk-language change*, *Target vs. outcome*, *Commitment disclosure*). Evidence, quotes, verification and scores are untouched. The showcase prompts are unchanged so the runs stay reproducible.
- **No allegation of wrongdoing.** Findings describe differences between disclosures; they do not allege intent, concealment or misconduct by any company.
- **Not investment or legal advice.** Outputs are research leads for human analysts.

### Manual spot-check against official `SEC.gov` filings

Four findings across the showcases were manually checked by opening the cited EDGAR HTML filings directly on `SEC.gov` and verifying both verbatim text and surrounding footnote context:

| Finding | Verbatim quotes in filing? | Inference holds? | Human inspection notes |
| :--- | :---: | :---: | :--- |
| **`BIGTECH_5` F01** (*Server useful-life divergence*) | Yes (`3/3` exact in [MSFT FY23](https://www.sec.gov/Archives/edgar/data/789019/000095017023035122/msft-20230630.htm), [AMZN FY24](https://www.sec.gov/Archives/edgar/data/1018724/000101872425000004/amzn-20241231.htm), [META FY25](https://www.sec.gov/Archives/edgar/data/1326801/000162828026003942/meta-20251231.htm)) | **Yes** | All three Note 1 disclosures appear verbatim; AMZN explicitly anticipates lower 2025 operating income from shortening a subset of server/network lives (`6 → 5` yrs) effective Jan 1, 2025, the same date META lengthened most server lives to `5.5` yrs. |
| **`AI_CONTAGION` F01** (*`$589.1B` uncommenced datacenter leases*) | Yes (`2/2` exact in [MSFT FY26 Note 13](https://www.sec.gov/Archives/edgar/data/789019/000119312526323660/msft-20260630.htm), [ORCL FY26 Note 9](https://www.sec.gov/Archives/edgar/data/1341439/000119312526277521/orcl-20260531.htm)) | **Yes** | Both figures (`$329.1B` MSFT, `$260B` ORCL) sit directly below the lease maturity tables; ORCL's immediately following clause explicitly confirms the `$260B` commitments *"were not reflected on our consolidated balance sheet as of May 31, 2026"*. |
| **`TSLA_PROXIES` F06** (*Texas reincorporation rights vs. `3%` suit barrier*) | Yes (`2/2` exact in [Apr 2024 DEF 14A](https://www.sec.gov/Archives/edgar/data/1318605/000110465924053333/tm2326076d15_def14a.htm), [Sep 2025 DEF 14A](https://www.sec.gov/Archives/edgar/data/1318605/000110465925090866/tm252289-12_def14a.htm)) | **Yes (with nuance)** | Contrast holds, with two nuances noted on inspection: Quote 2 appears inside the Proposal Ten Stockholder Supporting Statement of the Sep 2025 `DEF 14A` (noting the `3%` hurdle equals `~$30B`), and the LLM summary labeled the Sep 2025 proxy as "2026 proxy". |
| **`NVDA` F04** (*Arm pending acquisition to termination charge*) | Yes (`2/2` exact in [NVDA FY21 Item 1](https://www.sec.gov/Archives/edgar/data/1045810/000104581021000010/nvda-20210131.htm), [NVDA FY22 Item 7](https://www.sec.gov/Archives/edgar/data/1045810/000104581022000036/nvda-20220130.htm)) | **Yes** | FY21 Item 1 describes active regulatory engagement and a `$1.25B` refund clause; FY22 Item 7 confirms Feb 8, 2022 termination due to regulatory challenges and an expected `$1.36B` operating write-off (`$1.35B` realized in FY23). |

---

## Quickstart

```bash
git clone https://github.com/Danymarsan1/filing-xray.git
cd filing-xray
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # add SUBQ_API_KEY only for live runs
python -m filing_xray serve      # http://127.0.0.1:8000
```

CLI commands (live runs require `SUBQ_API_KEY` and a descriptive `SEC_USER_AGENT`):

```bash
# 5 companies, 60 filings, ~3.74M tokens in one Savant 1.4 request
python -m filing_xray audit-sector --id BIGTECH_5 --tickers AAPL MSFT GOOGL AMZN META --years 10 --q-filings 2 --max-tokens 3850000

# Single company cross-form audit: 10-K + 10-Q + DEF 14A proxy statements (~2.48M tokens)
python -m filing_xray audit TSLA --id TSLA_PROXIES --years 10 --q-filings 14 --proxies 10

# Reproduce non-circular co-retrieval, 10-event external ground truth & Snap negative controls
python -m filing_xray eval-rigor

# Offline: recompute evidence-span metrics and apply the editorial layer to every showcase
python -m filing_xray annotate

# Pre-registered point-in-time SEC enforcement backtests (Phase 1 & Phase 2), or re-score offline
python -m filing_xray backtest --phase 1
python -m filing_xray backtest-score --phase 1
python -m filing_xray backtest-score --phase 2

# Run unit tests (50 tests, incl. integrity checks on every committed quote, backtest SHA-256 & README claim)
pytest -v
```

## Repository layout

```
filing_xray/
  edgar.py         SEC EDGAR download, iXBRL-safe HTML cleanup, auto-hydration
  analyzer.py      Savant 1.4 single-company & multi-company prompts, streaming, cache Q&A
  verifier.py      Exact O(N) offset quote verifier, numeric guardrails, entity reconciler
  snap_engine.py   Snap 1.3 (/v1/systemone) risk matrix & finding scoring gate
  rag_baseline.py  64K BM25 & 128K 6-query RRF retrieval baselines
  eval_rigor.py    LLM-free co-retrieval, hybrid TF-IDF RRF, 15-turn grep agent, external benchmark & negative controls
  context_metrics.py    Evidence-span metrics (token distance in the packed prompt) & editorial layer
  backtest.py           Point-in-time SEC enforcement backtest: cutoff corpora, blind audits, pre-registered scoring
  empirical_studies.py  Internal numerical discrepancy filter, 1M-vs-3.74M window ablation & low-vs-max reasoning study
  pipeline.py           End-to-end audit orchestration
  server.py             FastAPI server, browser-direct BYOK EDGAR packer & inline quote verifier
web/index.html          Single-file interactive dashboard
data/showcase/          5 precomputed verified audits (JSON)
data/editorial.json     Neutral display titles & external validation links (model output untouched)
data/backtest/          Phase 1 & Phase 2 pre-registered cases, 16 blind runs, scores & manual adjudications
docs/                   Screenshots & reproducible JSON artifacts (rigor_eval, internal_discrepancies, ablations)
tests/                  Automated unit test suite (50 pytest tests)
```

## License

MIT. See [LICENSE](LICENSE).
