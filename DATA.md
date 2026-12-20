# Data

No raw data are included in this repository. The terms of reuse differ across sources, and two of
them (EM-DAT and the third-party FRED series such as the Cass freight indices) forbid redistribution.

## Rebuilding the data folder
1. Create an empty folder, for example `scri_data/`.
2. For every row of [`data/MANIFEST.csv`](data/MANIFEST.csv), download the file from `source_url` into
   `scri_data/<path>`. The per-source READMEs in `data/<source>/README.md` give the licence, coverage,
   encoding notes and any manual step (EM-DAT requires a free registered account at https://public.emdat.be;
   the USAID file comes from the Internet Archive snapshot of 29 January 2025).
3. Check the file sizes and row counts against `MANIFEST.csv`. Later releases of GSCPI, FRED, PortWatch
   and EPU/GPR extend the series, so numbers for the latest months can differ slightly.
4. Run the scripts with `SCRI_DATA=scri_data SCRI_RESULTS=<output folder>` (see README.md).

## Sources and licences (verified at retrieval, December 2026)
| Folder | Source | Licence / terms |
|---|---|---|
| `dataco/` | DataCo Smart Supply Chain, Mendeley Data V5, doi:10.17632/8gx2fvg2k6.5 | CC BY 4.0 |
| `usaid_scms/` | USAID SCMS Shipment Pricing Data (Internet Archive snapshot) | US Government work, public domain |
| `portwatch/` | IMF PortWatch, https://portwatch.imf.org | IMF PortWatch terms, with citation |
| `gscpi/` | NY Fed GSCPI, https://www.newyorkfed.org/research/policy/gscpi | Free use with attribution |
| `fred/` | FRED, https://fred.stlouisfed.org | Public; some series third-party copyrighted (not redistributed) |
| `worldbank/` | World Bank Pink Sheet and WDI | CC BY 4.0 |
| `uncertainty/` | EPU (policyuncertainty.com) and GPR (matteoiacoviello.com/gpr.htm) | Free research use with citation |
| `gdelt/` | GDELT DOC 2.0 API timelines (query definitions in the README) | Free use with attribution |
| `emdat/` | EM-DAT, CRED/UCLouvain, https://public.emdat.be | Registered non-commercial use; no redistribution |
