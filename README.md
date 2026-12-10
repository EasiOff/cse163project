# What Makes a Steam Game Loved?

CSE 163 final project by Antony Feng Hao Chong (Section AG).

This project collects data on 3,328 Steam games from the SteamSpy API and
the Steam Store API and asks how price, tags, Early Access status, and
indie status relate to the share of positive player reviews, and whether
a machine learning model can predict which games are rated at least 80%
positive.

## Repository layout

| Folder | What it is |
| --- | --- |
| `pt3/` | **The final project.** All code, tests, results, and figures used in the final report. Run everything from here. |
| `pt2_eda/` | The code and outputs as submitted for the EDA (Part 2). Kept for reference; `pt3/` supersedes it. |

## Setup

1. Install Python 3.10 or newer.
2. Install the libraries (pandas, numpy, matplotlib, seaborn, requests,
   scipy, scikit-learn, flake8):

   ```
   cd pt3
   pip install -r requirements.txt
   ```

No API keys or accounts are needed.

## Running the project

Run these commands from inside `pt3/`, in this order. Each step
reads the previous step's output. (The scripts find their data and
output folders on their own, so running them from the repository root,
e.g. `python pt3/analysis.py`, works too.)

1. **Collect the data** (about 4–5 hours because of the APIs' rate limits):

   ```
   python collect_data.py
   ```

   This saves every raw API response as JSON under `data/raw/`. You can
   stop it with Ctrl+C at any time; running it again resumes where it
   stopped. For a quick check that it works, run
   `python collect_data.py --limit 50` instead.

   If you already collected the data for the EDA, skip this step:
   `clean.py` automatically reads `pt2_eda/data/raw/` when
   `pt3/data/raw/` does not exist.

   To skip collection otherwise, download the raw responses from Google Drive
   (https://drive.google.com/drive/folders/1LoINPkeP2USV1Xqy3OLgLVsYuoS7Sspa?usp=sharing) and unzip them so the folders are
   `pt3/data/raw/steamspy/`, `pt3/data/raw/store/`, and
   `pt3/data/raw/steamspy_all/`.

2. **Clean and merge** (a few seconds):

   ```
   python clean.py
   ```

   This writes `data/clean/steamspy.csv`, `data/clean/store.csv`, and the
   merged `data/clean/games.csv`.

3. **Exploratory data analysis** (a few seconds):

   ```
   python eda.py
   ```

   This writes `results/eda_summary.txt`, `results/tag_counts.csv`, and
   `figures/fig1`–`fig7`.

4. **Final analysis** (about 2–3 minutes, mostly model tuning):

   ```
   python analysis.py
   ```

   This writes `results/analysis_summary.txt` (every number in the final
   report), `results/model_results.csv`, and `figures/final1`–`final5`.

5. **Tests** (a few seconds, no internet needed):

   ```
   python test_steam.py
   python test_analysis.py
   ```

Random seeds are fixed, so rerunning steps 2–4 on the same raw data gives
the same numbers as the report.

## Files in `pt3/`

| File | Description |
| --- | --- |
| `collect_data.py` | Downloads SteamSpy and Steam Store API responses for each game with rate limiting, retries, and caching. |
| `clean.py` | Parses the raw JSON (owner ranges, release dates, HTML language lists, tags), drops non-games and software, and joins the two sources on `appid`. |
| `eda.py` | Exploratory data analysis: table sizes, missing data, summaries, sanity checks, and the EDA plots. |
| `analysis.py` | Answers RQ1–RQ4: bootstrap confidence intervals and Mann-Whitney / Kruskal-Wallis tests for RQ1–RQ3, and tuned logistic regression, random forest, and gradient boosting models with permutation importance for RQ4. |
| `test_steam.py` | Tests for `collect_data.py` and `clean.py`, using hand-written inputs and fake API responses. |
| `test_analysis.py` | Tests for `analysis.py`, using small hand-made tables with known answers. |
| `requirements.txt` | Python libraries to install. |
| `results/` | Text and CSV outputs of `eda.py` and `analysis.py`. |
| `figures/` | Every figure in the EDA and final reports. |

`data/` is not stored in the repository because it is large; steps 1–2
recreate it.
