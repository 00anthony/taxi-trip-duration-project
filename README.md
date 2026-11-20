# NYC Taxi Trip Duration — CS4347 Project

Predicting NYC yellow taxi trip duration (minutes) from pickup-time information, using the NYC TLC August 2026 trip records plus Open-Meteo weather and the TLC zone lookup.

**Team:** Anthony Tijerina (Vdc50), Jashan Preet Singh (Yrk15), Angel Ramirez Ibarra (Boj9)

## Setup

1. Clone the repo and open a terminal in it.
2. Install packages: `pip install -r requirements.txt` (Anaconda already has most of them).
3. Download `yellow_tripdata_2026-08.parquet` from https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page (2026 → August → Yellow Taxi Trip Records) and put it in `data/`.
4. Open `ProjectProgress.ipynb` in Jupyter and run **Kernel → Restart & Run All**. Parts 1–2 download the zone lookup and weather automatically on the first run.

## Files

| File | What it is |
|---|---|
| `ProjectProgress.ipynb` | The progress report: report text + all code (Parts 0–8). This is what we submit. |
| `verify_dataset.py` | Dataset sanity check used for the proposal |
| `ProjectProposal.md` | Our approved proposal |
| `data/` | Data files (not committed to git — each person downloads their own) |
| `figures/` | PNGs saved by the notebook |

## Who owns what

| Part | Owner |
|---|---|
| 0–2 Setup, cleaning, joins, EDA | Anthony |
| 3 Split + baselines, 6 Gradient boosting + tuning | Jashan |
| 4 Features, 5 HD-curse experiments, 7 Error analysis | Angel |
| 8 Summary + remaining-week plan | Everyone |

## Git rules (to avoid notebook merge conflicts)

Notebooks merge badly. **Do not edit `ProjectProgress.ipynb` directly.**
1. Copy it to `work/<yourname>.ipynb` and work only in your own copy.
2. Commit and push your copy as often as you like.
3. When your part works, post in the group chat. Anthony pastes the finished cells into `ProjectProgress.ipynb` and does the final full run.
