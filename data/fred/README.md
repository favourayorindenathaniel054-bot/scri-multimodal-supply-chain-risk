# FRED macroeconomic, freight and price series
**Source:** Federal Reserve Bank of St. Louis, FRED, https://fred.stlouisfed.org (fredgraph.csv endpoint).
**Licence:** public; some series carry third-party copyright (e.g. Cass, ICE BofA); cite FRED and the original source.
**Files:** one CSV per series (columns observation_date, SERIES) and merged_monthly.csv (all series resampled to month start by mean, 1,368 months).
| Series | Description | Freq. |
|---|---|---|
| PPIACO | PPI, all commodities | M |
| CPIAUCSL | CPI, all urban consumers | M |
| INDPRO / IPMAN | Industrial production, total / manufacturing | M |
| ISRATIO | Total business inventories-to-sales ratio | M |
| BUSINV | Total business inventories | M |
| AMTMNO | Manufacturers' new orders | M |
| RSAFS | Retail and food services sales | M |
| MANEMP | Manufacturing employment | M |
| TSIFRGHT | Freight Transportation Services Index | M |
| FRGSHPUSM649NCIS / FRGEXPUSM649NCIS | Cass Freight Index, shipments / expenditures | M |
| PCU483111483111 | PPI, deep-sea freight transportation | M |
| PCU4841214841212 | PPI, long-distance truckload | M |
| WPU3012 | PPI, air freight | M |
| DCOILWTICO / DCOILBRENTEU | WTI / Brent crude | D |
| DHHNGSP | Henry Hub natural gas | D |
| PCOPPUSDM / PALUMUSDM / PWHEAMTUSDM | Copper / aluminium / wheat prices | M |
| DTWEXBGS | Broad trade-weighted US dollar index | D |
| FEDFUNDS | Federal funds rate | M |
| T10Y2Y | 10y minus 2y Treasury spread | D |
| VIXCLS | CBOE VIX | D |
| UMCSENT | U. Michigan consumer sentiment | M |
**Note:** daily series run into December 2026, so that month is incomplete in merged_monthly.csv.
