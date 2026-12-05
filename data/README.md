# Data access

The original project used match results and standings collected from [Flashscore](https://www.flashscore.fr/football/maroc/botola-pro/resultats/). Historical raw CSV files, row-level predictions, engineered datasets and serialized models are not included in this public package. Use only data you have permission to access and reuse.

For local reproduction, copy authorized original season files named `botola_matches_YYYY_YYYY.csv` into the **repository root**, not this directory. The existing scripts use root-relative paths. The original snapshot contains 3,784 match records, including 184 matches in the 2025–2026 season, through 9 June 2026. Historical data must be supplied separately; the provided scraper is configured for one season at a time and may require adaptation.
