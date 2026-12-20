# Data catalogue: Predictive Supply Chain Risk Intelligence

Records of the data used in the study, retrieved 16 December 2026. **No raw data are stored in
this repository.** Each subfolder holds a README with the source URL, licence, file names,
coverage and known caveats; `MANIFEST.csv` lists every file used (path, bytes, rows, source
URL, UTC retrieval time). Download each file from its source into the same relative path
under a folder of your choice and point `SCRI_DATA` to that folder.

| Folder | Modality in the framework | Content | Coverage | Files / size |
|---|---|---|---|---|
| `dataco/` | Firm-level tabular (orders, delivery risk) and behavioural logs | DataCo Smart Supply Chain | 2015-2018, 180,519 orders; 469,977 log rows | 3 / 191 MB |
| `usaid_scms/` | Shipment-level tabular (freight cost, delay) | USAID SCMS Shipment Pricing | 2006-2015, 10,324 shipments | 1 / 3.8 MB |
| `portwatch/` | Maritime / AIS-derived operational signals | IMF PortWatch chokepoints and top-60 ports | daily, 2019-01-01 to Dec 2026 | 5 / 35 MB |
| `gscpi/` | Systemic disruption index (target / covariate) | NY Fed Global Supply Chain Pressure Index | monthly, 1997 onward | 1 / 0.3 MB |
| `uncertainty/` | Policy and geopolitical risk | EPU (global, US daily) and GPR (monthly, daily) | 1900/1985 onward | 4 / 6.3 MB |
| `worldbank/` | Commodity prices and country logistics context | Pink Sheet; 7 WDI indicators | monthly 1960 onward; annual 2000-2025 | 15 / 14 MB |
| `fred/` | Macroeconomic, freight and price indicators | 26 FRED series plus merged monthly panel | varies; merged panel 1,368 months | 27 / 1.5 MB |
| `emdat/` | Natural and technological disaster shocks | EM-DAT public export (author's account) | events 2000-2026, 17,253 | 1 / 6.5 MB |
| `gdelt/` | News text signals (volume and tone) | GDELT DOC 2.0 timelines, 5 topics (partial) | daily, 2017-2025 | 6 / 0.7 MB |

## Known gaps and caveats
- **GDELT is partial.** The API throttled requests (HTTP 429). Tone exists for five topics
  and article volume only for "supply chain disruption". Missing: tone for shipping delays,
  Suez Canal, Red Sea shipping, export ban; volume for the other eight topics. Headline
  lists were deliberately not collected (author's decision). Days with no matching
  articles may show tone 0; treat these as missing, not neutral.
- **USAID** came from the Internet Archive snapshot of 2025-01-29 because data.usaid.gov
  has been retired; the file matches the archive's digest.
- `gscpi/gscpi_data.xlsx` is a legacy .xls file despite its extension; read it with `xlrd`.
- Several daily series run into December 2026, so that month is incomplete.

## Sources not collected (require login, licence or API key)
| Source | Link | Why |
|---|---|---|
| DataCo on Kaggle | https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis | Not needed: identical Mendeley copy used |
| UN Comtrade (bilateral trade flows) | https://comtradeplus.un.org/ | Free API key required |
| Freightos Baltic Index / Drewry WCI (container freight rates) | https://fbx.freightos.com/ ; https://www.drewry.co.uk/supply-chain-advisors/world-container-index | Proprietary history |
| Baltic Dry Index | https://www.balticexchange.com/ | Licensed data |
