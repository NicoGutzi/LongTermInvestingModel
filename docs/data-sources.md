# Data sources

Coverage was checked on **2026-12-24** by querying the sources directly. Recheck before relying on
it. Rule (**Decided**): free sources only; registering for an API key is fine.

## Prices in use (Yahoo Finance via `yfinance`)

| Index | Ticker | From | Contents |
|---|---|---|---|
| MSCI World | `^990100-USD-STRD` | 1972-01 | Price only, without dividends, USD |
| MSCI Europe | `^990500-EUR-STRD` | 1998-12 | Price only, without dividends, EUR |
| Emerging Markets | `EEM` | 2003-04 | An ETF, not an index, USD |

### Problems

- **Dividends are treated inconsistently.** The MSCI series exclude them. `yfinance` adjusts `EEM`
  for them by default. If cash earns interest while the index pays no dividends, the comparison
  favours cash and therefore the model.
- **Opening prices are unreliable.** For MSCI World, open equals close on every row before 2000 and
  on many rows after. The environments currently trade at the open.
- **There is no volume** for the two MSCI series; the column is always 0.
- **There are bad values.** MSCI World shows 1,180.30 on 2001-04-03, a rise of about 12 % that is
  reversed the next day, while the S&P 500 fell by about 3 %. Some values are also repeated on the
  following day.
- **`inception_date` in the config is not the data start** and is not used by the code.

## Economic data in use (FRED)

| Series | Meaning | Frequency | Last value | Verdict |
|---|---|---|---|---|
| `FPCPITOTLZGUSA` | Inflation USA | **Yearly** | 2024 | Replace |
| `FPCPITOTLZGEUU`, `…JPN`, `…CHN`, `…IND` | Inflation EU, Japan, China, India | **Yearly** | 2025 | Replace or drop |
| `CPALTT01BRM659N` | Inflation Brazil | Monthly | 2025-04 | Stopped |
| `FEDFUNDS` | Interest rate USA | Monthly | 2026-11 | Keep |
| `IRLTLT01EZM156N` | 10-year yield euro area | Monthly | 2026-01 | Delayed or stopped, replace |
| `IRLTLT01JPM156N` | 10-year yield Japan | Monthly | 2026-11 | Keep |
| `IR3TTS01CNM156N` | 3-month rate China | Monthly | 2023-11 | Stopped |
| `INTGSTBRM193N` | Treasury bill rate Brazil | Monthly | 2026-11 | Keep |
| `INDIRLTLT01STM` | 10-year yield India | Monthly | 2026-11 | Starts only in 2011-12 |
| `UNRATE` | Unemployment USA | Monthly | 2026-11 | Keep |
| `LRHUTTTTEUM156S` | Unemployment EU | Monthly | 2020-01 | Stopped |
| `LRHUTTTTJPM156S` | Unemployment Japan | Monthly | 2026-10 | Keep |

Two consequences:

- **Look-ahead.** A yearly inflation value is dated 1 January but only known after the year ends.
  Forward-filling it from January shows the model the future.
- **Stale values.** Forward-filling a series that has stopped feeds in an old value forever. The
  missing-value flag does not detect this.

The interest rate group also mixes short-term and 10-year rates under one name.

## Candidates

The order is a judgement based on [literature.md](literature.md), history and update frequency. Each
feature still has to prove itself out of sample.

### Add first: features from the index itself

No new source is needed, and they cover the full history: 12-month return, distance to the 200-day
average, volatility, downside deviation (volatility of losses only) and current drawdown.

### Add first: external data

| Data | Source | From | Why |
|---|---|---|---|
| Yield curve: `DGS10` minus `DTB3` | FRED | 1962, daily | Widely used recession indicator. Longer than the ready-made `T10Y3M` (1982). |
| Credit spread: `BAA` minus `AAA` | FRED | 1919, monthly | Stress in the bond market, covers the full MSCI World history |
| Credit spread `BAA10Y` | FRED | 1986, daily | Faster version of the row above |
| Excess bond premium | [Federal Reserve CSV](https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv) | 1973, monthly | Risk appetite of investors. Has no publication dates; check for revisions. |
| Volatility `VIXCLS` | FRED | 1990, daily | Expected market volatility |
| Financial conditions `NFCI` | FRED | 1971, weekly | Combines many stress indicators. Revised over time, so it needs vintages. |
| Recession signal `SAHMREALTIME` | FRED | 1959-12, monthly | Rise in US unemployment, built from data as first known |
| Building permits `PERMIT` | FRED | 1960, monthly | Leading indicator of the US economy. Needs vintages. |
| US dollar index `DX-Y.NYB` | Yahoo | 1971, daily | Mainly for emerging markets |
| 3-month Treasury bill `DTB3` | FRED | 1954, daily | Interest on cash in USD, and its change as a sign of central bank policy |
| ECB deposit rate `ECBDFR` | FRED | 1999, daily | Interest on cash in EUR |
| US inflation `CPIAUCSL` | FRED | 1947, monthly | Replaces the yearly series |
| Euro area inflation `CP0000EZ19M086NEST` | FRED | 1996-12, monthly | Replaces the yearly series |
| First-published values | [ALFRED](https://fred.stlouisfed.org/docs/api/fred/series_observations.html), same API and key | Varies | Values as known at the time, using `output_type=4` or `realtime_start` / `realtime_end` |
| Total return, developed markets and Europe | [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | Developed: 1990-07, daily | Includes dividends, USD. The Europe start date is unverified. |
| Total return, MSCI Europe | Yahoo `^990500-EUR-NETR` | 1998-12 | Net dividends included, EUR |

### Consider later

| Data | Source | Note |
|---|---|---|
| Euro yield curve, €STR | [ECB Data Portal](https://data.ecb.europa.eu/help/api/overview) | Works without a key. From 2004-09 and 2019-10. |
| Weekly jobless claims `ICSA` | FRED | From 1967 |
| Valuation (Shiller CAPE) | [shillerdata.com](https://shillerdata.com/) | US only, monthly. Says something about the next 10 years, little about the next weeks. |
| Money supply `M2SL`, central bank assets `WALCL` and `ECBASSETSW` | FRED | From 1959, 2002-12 and 1999. Balance sheets cover few market cycles. |
| US activity `CFNAI`, consumer sentiment `UMCSENT` | FRED | From 1967 and 1952. Overlap with the series above. |
| Leading indicators `USALOLITOAASTSAM`, `CHNLOLITOAASTSAM` | FRED (OECD) | From 1955 and 1992. China is relevant for emerging markets. Needs vintages. |
| Policy uncertainty `USEPUINDXD` | FRED | From 1985, daily, noisy |
| Real yield `DFII10`, bond volatility `^MOVE` | FRED, Yahoo | From 2003 and 2002, too short for most training |
| Copper `PCOPPUSDM` | FRED | From 1992, monthly |
| Oil `DCOILWTICO`, EUR/USD `DEXUSEU` | FRED | From 1986 and 1999 |
| Emerging markets total return | Kenneth French Data Library | Monthly only |
| MSCI World total return | [MSCI index data search](https://www.msci.com/) | Manual download. Check the terms first. |

### Do not use

| Data | Reason |
|---|---|
| `BAMLH0A0HYM2` (high-yield spread) | FRED only provides 3 years since April 2026. Use `BAA10Y`. |
| `^990100-USD-NETR`, `^891800-USD-STRD`, `^891800-USD-NETR` on Yahoo | Only one day of data |
| ECB series `ICP/M.U2.N.000000.4.ANR` | Ends in 2025-12. Use the FRED series above. |
| Company profits `CP`, bank lending survey `DRTSCILM` | Quarterly, and profits are published late. Too slow for weekly decisions. |
| `EA19LOLITOAASTSAM`, `USSLIND` | Stopped in 2022-11 and 2020-02 |
| `USREC` as a model feature | Recessions are dated long afterwards, so it leaks the future. Fine for charts. |

More features are not automatically better. Weekly decisions leave only about 520 samples per
10 years. Start with about 10 features. Add a feature with a stated reason and keep it only if it
helps out of sample. Series that start late shorten the training data for every feature used with
them.

## Licences

- FRED: personal use of third-party series is covered. Other uses need the owner's permission. The
  API terms require a notice, which is in the [README](../README.md).
- MSCI and Yahoo data: do not redistribute.
- **Never commit downloaded data.** This repository is public.
