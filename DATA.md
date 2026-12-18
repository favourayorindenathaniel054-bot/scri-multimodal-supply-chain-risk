# Data
Raw data are not included in this repository. Download each source from its provider (see the manuscript's Data availability table) into a folder and set `SCRI_DATA` to that folder. EM-DAT must be obtained by each user under the CRED licence and must not be redistributed. Third-party FRED series (Cass freight indices, VIX) are likewise not redistributed.
Run: `SCRI_DATA=<data dir> SCRI_RESULTS=<out dir> python3 code/expN_*.py` (Python 3.13, `pip install -r code/requirements.txt`). Run scripts one at a time.
