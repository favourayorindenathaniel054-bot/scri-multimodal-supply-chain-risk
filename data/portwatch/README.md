# IMF PortWatch: daily port and chokepoint activity
**Source:** IMF PortWatch (IMF and University of Oxford), https://portwatch.imf.org, downloaded from its public ArcGIS feature services (Daily_Chokepoints_Data, Daily_Ports_Data, PortWatch_chokepoints_database, PortWatch_ports_database).
**Licence:** IMF open data terms; cite as IMF PortWatch (Arslanalp, Koepke & Verschuur, 2023, IMF WP/23/149).
**Files:** Daily_Chokepoints_Data.csv (9.4 MB, 81,312 rows: 28 chokepoints, 2019-01-01 to 2026-12-13); Daily_Ports_Data_top60.csv (25.3 MB, 174,120 rows: 60 ports, 2019-01-01 to 2026-12-11); PortWatch_ports_database.csv and PortWatch_chokepoints_database.csv (lookups); top60_ports_ranking.csv.
**Key variables:** date, portid / portname, country, ISO3, n_total and n_ by vessel type (container, dry bulk, general cargo, roro, tanker), portcalls and capacity (metric tonnes), import / export volumes by vessel type.
**Selection:** the 60 ports with the highest vessel_count_total in PortWatch's ports table (the server would not compute average daily calls).
**Use in the framework:** AIS-derived operational signals; disruption events (Suez 2021, Red Sea 2023-24, Panama drought 2023) are visible as transit drops.
