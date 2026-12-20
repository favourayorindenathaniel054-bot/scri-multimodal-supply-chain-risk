# GDELT DOC 2.0 news timelines (partial)
**Source:** The GDELT Project, DOC 2.0 API, https://api.gdeltproject.org/api/v2/doc/doc (modes timelinevolraw and timelinetone, from 2017-01-01).
**Licence:** free for research use with attribution to the GDELT Project.
**Files (one folder per query):**
- supply_chain_disruption/timelinevolraw.csv (daily matching-article count and total monitored articles) and timelinetone.csv
- port_congestion/timelinetone.csv
- semiconductor_shortage/timelinetone.csv
- factory_shutdown/timelinetone.csv
- labor_strike_port/timelinetone.csv
**Coverage:** daily, 2017-2025; tone files cover 3,266 of 3,287 days.
**Query notes:** multi-word topics were searched as exact phrases, except "labor strike port", which was searched as three separate words.
**Missing because of API throttling (HTTP 429):** tone for shipping delays, Suez Canal, Red Sea shipping, export ban; volume for every topic except supply chain disruption. Headline lists were not collected, by the author's decision.
**Caveat:** a tone of 0 on days with no matching articles should be treated as missing, not neutral.
**Use in the framework:** the text modality, as daily news-attention and sentiment signals.
