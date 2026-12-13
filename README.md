# filing-xray

**3.74M-Token Cross-Company & Cross-Form SEC EDGAR Forensic Intelligence powered by BOTH SubQ models: Savant 1.4 (System 2) + Snap 1.3 (System 1)**

**Live Interactive Demo:** **[https://filing-xray.vercel.app](https://filing-xray.vercel.app)** *(zero install — explore `BIGTECH_5` 3.74M tok, `AI_CONTAGION` 3.45M tok, `TSLA_PROXIES` 2.48M tok, `TSLA` & `NVDA` instantly)*

![filing-xray cross-company SEC disclosure arc map](docs/xray-dashboard.png)

![SubQ Snap 1.3 decade probabilistic risk matrix & System 1-to-2 drill-down](docs/snap-risk-matrix.png)

![2-Tier BM25 & Multi-Query RRF RAG scaling curve vs Full-Context Savant 1.4](docs/rag-scaling-curve.png)

![Cross-form DEF 14A Annual Proxy vs 10-K Governance X-Ray](docs/proxy-governance-xray.png)

`filing-xray` ingests **entire 10-year cohorts of official SEC EDGAR filings (`10-K`, `10-Q` & `DEF 14A` Annual Proxy Statements) — up to `60` complete filings (`3,744,773` tokens, `93.6%` of Savant's 4M window) in ONE single streaming request —** and pairs **SubQ Savant 1.4** with **SubQ Snap 1.3** to uncover, programmatically verify, and probabilistically score cross-company balance-sheet contagion, off-balance-sheet lease overhangs, Proxy-vs-10-K governance contradictions, and depreciation divergences that neither `64K–128K` RAG nor `1M`-context models can see.

---

## Verified Benchmarks Across 5 Pre-Computed Live Audits (`715K` → `3.74M` Tokens)

Across **5 pre-computed institutional showcases** (**166 full SEC filing passes**, `106` unique `SEC.gov` filings cached & verified):
* **Up to `3,744,773` prompt tokens in 1 HTTP request** (`60` complete `10-K`/`10-Q` filings across `AAPL + MSFT + GOOGL + AMZN + META`, `2016–2026`, zero chunking, zero vector DBs)
* **`61 / 61` forensic findings uncovered by SubQ Savant 1.4** vs **`5 / 61 (8.2% recall)` on 64K Single-Query BM25 RAG** and **`5 / 61 (8.2% recall)` on 128K 6-Query RRF RAG** running on the **exact same `subq-savant-1.4` model** (*including **`0 / 11 (0.0%)`** RAG recall on `TSLA_PROXIES` cross-form `DEF 14A` vs `10-K` contradictions and **`0 / 14 (0.0%)`** 64K RAG recall on `BIGTECH_5`*)
* **`240 / 240 (100.0%)` verbatim `SEC.gov` quotes programmatically verified** (`132/132` audit finding quotes + `108/108` follow-up Q&A citations) via exact `O(N)` character-offset mapping and strict 100% numeric/currency anti-hallucination guardrails
* **`1,345` calibrated probabilistic decisions** executed by **SubQ Snap 1.3** (`POST /v1/systemone`) across all `score`, `noul`, and `choice` primitives with **`$0` output token cost**
* **`99.998%` Prompt-Cache Hit on Multi-Million-Token Corpora:** Follow-up corpus Q&A reuses `3,452,928 / 3,453,006` cached tokens in `50.6s` for **`$0.0362`** (*286× cheaper than `$10.36` equivalent input at `$3/1M`*)

| Showcase | Filings in 1 Request | Savant 1.4 Context | 64K RAG | 128K 6-Q RRF RAG | Savant 1-Shot | Quotes Verified (Audit + Q&A) | Snap 1.3 Decisions ($0 out) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ★ **`BIGTECH_5`** (`AAPL·MSFT·GOOGL·AMZN·META`) | **60** (`50× 10-K`, `10× 10-Q`) | **`3,744,773` tok** | `0/14` (`0.0%`) | `1/14` (`7.1%`) | **`14/14` (`100%`)** | **`37/37` + `20/20` (`100%`)** | **462 dec · `23.3s` · `$0.168`** |
| ★ **`AI_CONTAGION`** (`NVDA·MSFT·META·ORCL`) | **48** (`40× 10-K`, `8× 10-Q`) | **`3,452,785` tok** | `1/12` (`8.3%`) | `2/12` (`16.7%`) | **`12/12` (`100%`)** | **`24/24` + `17/17` (`100%`)** | **372 dec · `26.7s` · `$0.153`** |
| ★ **`TSLA_PROXIES`** (`10-K` + `10-Q` + `DEF 14A`) | **34** (`10× 10-K`, `10× DEF 14A`, `14× 10-Q`) | **`2,479,720` tok** | **`0/11` (`0.0%`)** | **`0/11` (`0.0%`)** | **`11/11` (`100%`)** | **`22/22` + `22/22` (`100%`)** | **271 dec · `15.4s` · `$0.102`** |
| **`TSLA`** (10-Yr `10-K` + `10-Q`) | **12** (`10× 10-K`, `2× 10-Q`) | `1,058,995` tok | `2/12` (`16.7%`) | `1/12` (`8.3%`) | **`12/12` (`100%`)** | **`25/25` + `26/26` (`100%`)** | **120 dec · `8.1s` · `$0.049`** |
| **`NVDA`** (10-Yr `10-K` + `10-Q`) | **12** (`10× 10-K`, `2× 10-Q`) | `715,186` tok | `2/12` (`16.7%`) | `1/12` (`8.3%`) | **`12/12` (`100%`)** | **`24/24` + `23/23` (`100%`)** | **120 dec · `8.4s` · `$0.032`** |
| **TOTAL / AGGREGATE** | **166 filing passes** | **`11.45M` audit tok** | **`5/61` (`8.2%`)** | **`5/61` (`8.2%`)** | **`61/61` (`100%`)** | **`240 / 240` (`100.0%`)** | **`1,345` decisions (`$0` out)** |

### Selected Verified Forensic Findings (Missed by Both 64K & 128K Multi-Query RAG)
* **`BIGTECH_5` F01 & F02 (`MSFT ↔ AMZN ↔ GOOGL ↔ META` · Snap `98.4%` conf):** *Synchronized server useful-life extensions (`3 → 6` yrs at MSFT/GOOGL, `5.5` yrs at META) quietly inflated reported operating income by billions—before AMZN reversed server lives (`6 → 5` yrs) due to faster AI hardware obsolescence*
* **`BIGTECH_5` F05 (`GOOGL ↔ META` · Snap `96.1%` conf · `2.83/4` materiality):** *Non-cancelable purchase commitments surge to `$924.4B` at Alphabet and `$454.52B` at Meta (`$1.38T` combined across just two hyperscalers)*
* **`AI_CONTAGION` F01 (`MSFT ↔ ORCL` · Snap `86.2%` conf · `3.28/4` materiality):** *`$589B` combined uncommenced data-center leases off balance sheet (`$329.1B` at MSFT + `$260B` at ORCL)*
* **`TSLA_PROXIES` F06 (`DEF 14A 2024 → DEF 14A 2026` · Snap `99.4%` conf):** *2024 Proxy promised shareholders "equivalent" rights upon Texas reincorporation—followed by a `3%` (`>$30B`) ownership bylaw barrier blocking derivative suits*
* **`TSLA_PROXIES` F02 & F10 (`10-K ↔ DEF 14A` · Snap `98.9%–99.6%` conf):** *Musk pledged shares climbed to `236M` while "100% at-risk" pay rhetoric shifted to service-vesting restricted stock*
* **`NVDA` F06 & F10 (`2017 → 2026` · Snap `100%` conf · `3.44/4` materiality):** *From no long-term foundry contracts to `$390B` supply commitments and `$118B` credit-support guarantees (`$105B` SB Energy)*

---

## How We Used SubQ Savant 1.4 + SubQ Snap 1.3

1. **System 2 — SubQ Savant 1.4 (`POST /v1/chat/completions`, `subq-savant-1.4`):**
   * **Cross-Company Sector Contagion (`3.45M–3.74M` tokens)** & **Cross-Form Proxy-vs-10-K Governance X-Ray (`2.48M` tokens):** Streams up to 60 complete SEC filings in **one single request** (`stream=True`, `reasoning_effort="low"`, `max_tokens=65536`) to reconcile counterparty footnotes and proxy statements across decades.
   * **99.998% Prompt-Cached Corpus Q&A (`$0.01/1M` cached input):** Preserves the exact `system + user(corpus) + assistant` prefix so analysts interrogate 3.45M+ tokens interactively in ~50s for `~$0.036`.
2. **System 1 — SubQ Snap 1.3 (`POST /v1/systemone`, `subq-snap-1.3`):**
   Executes **1,345 calibrated probabilistic judgments** (`score`, `noul`, `choice`) at **`$0` output cost**:
   * **Decade Risk Matrix (`7` simultaneous decisions × every complete filing):** Scores 6 risk dimensions (`0.0–4.0` continuous `score`) + defensive tone probability (`noul`), with cohort vs per-company pills and **clickable cells** linking directly to matching Savant 1.4 findings.
   * **Independent Finding Verification Gate (`3` decisions × every Savant finding):** Audits Contradiction Confidence (`noul` — even catching prose-vs-citation entity mismatches automatically!), Investor Materiality (`score`, `0–4`), and Institutional Desk Routing (`choice`).
3. **Exact-Offset & Numeric-Strict Quote Verifier (`filing_xray/verifier.py`):**
   Maps every normalized character back to its exact index in the iXBRL-cleaned `SEC.gov` filing, enforces 100% numeric/dollar/percentage parity, reconciles cross-filing entity attribution, and powers the UI's inline **Inspect SEC context** viewer.
4. **2-Tier Reproducible RAG Scaling Benchmark (`filing_xray/rag_baseline.py`):**
   Evaluates both **64K Single-Query BM25 RAG** and **128K Multi-Query Reciprocal Rank Fusion (`RRF`, 6 forensic sub-queries)** on the **exact same `subq-savant-1.4` model**.

---

## Quickstart

```bash
git clone https://github.com/Danymarsan1/filing-xray.git
cd filing-xray
python -m venv .venv
.venv\Scripts\activate   # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # Optional for browsing pre-computed showcases; add SUBQ_API_KEY for live runs
python -m filing_xray serve
```
Open **http://127.0.0.1:8000** to explore **`BIGTECH_5` (`3.74M` tok)**, **`AI_CONTAGION` (`3.45M` tok)**, **`TSLA_PROXIES` (`2.48M` tok)**, **`TSLA`**, and **`NVDA`**, or run live audits from the CLI:
```bash
# ~3.74M-token 5-company 60-filing sector contagion audit in ONE Savant 1.4 request
python -m filing_xray audit-sector --id BIGTECH_5 --tickers AAPL MSFT GOOGL AMZN META --years 10 --q-filings 2 --max-tokens 3850000

# ~2.48M-token cross-form 10-K + 10-Q + DEF 14A Proxy governance audit
python -m filing_xray audit TSLA --id TSLA_PROXIES --years 10 --q-filings 14 --proxies 10

# Run unit tests
pytest -v
```

Built for **The Contextmaxxing Competition** by `@subquadratic` (`#BuiltWithSavant #contest`).
