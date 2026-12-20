# USAID Supply Chain Shipment Pricing Data (SCMS)
**Source:** USAID Supply Chain Management System, originally https://data.usaid.gov (dataset a3rc-nmf6, now retired). Retrieved from the Internet Archive snapshot of 2025-01-29: https://web.archive.org/web/20250129185137/https://data.usaid.gov/api/views/a3rc-nmf6/rows.csv?accessType=DOWNLOAD
**Licence:** US Government work, public domain.
**File:** Supply_Chain_Shipment_Pricing_Data.csv (3.8 MB, 10,324 rows, 33 columns); matches the archive digest.
**Coverage:** health-commodity shipments to ~43 countries, 2006-2015.
**Key variables:** id, project code, country, managed by, fulfill via, vendor inco term, shipment mode, scheduled delivery date, delivered to client date, delivery recorded date, product group, sub classification, vendor, molecule/test type, dosage form, line item quantity, line item value, pack price, unit price, manufacturing site, weight (kilograms), freight cost (usd), line item insurance (usd).
**Use in the framework:** shipment-level delay (delivered minus scheduled date) and freight-cost modelling; out-of-domain validation for the delay model.
**Cleaning needed:** column names are lowercase; some weight and freight cells hold text such as "Freight Included in Commodity Cost" or "See ASN-..." references.
