# Steam final analysis

This directory contains the final analysis for the CSE 163 Steam project.
It answers four research questions using the cleaned game table produced
by the data collection and cleaning pipeline in `pt2_eda/`:

1. How does positive-review share vary by price band?
2. Which tags and Early Access status are associated with the highest and
   lowest positive-review shares?
3. How have the share and median rating of indie games changed by release
   year?
4. How well can game ratings be predicted, and which features matter most?

## Setup and run

From the repository root, install the dependencies shared by pt2 and pt3:

```text
python -m pip install -r requirements.txt
```

Follow the setup and data-generation steps in [`pt2_eda/README.md`](../pt2_eda/README.md)
to create `pt2_eda/data/clean/games.csv`. Then, from the `pt2_eda/`
directory, run:

```text
python -c "import sys; sys.path.insert(0, '../pt3'); import analysis; analysis.main()"
```

The analysis reads the cleaned data and writes its summary to
`pt2_eda/results/analysis_summary.txt`, its model scores to
`pt2_eda/results/model_results.csv`, and its final figures to
`pt2_eda/figures/`.
