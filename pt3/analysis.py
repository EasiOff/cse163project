"""
Antony Feng Hao Chong
Section: AG
CSE 163

Answers the four research questions using the merged table made by
clean.py (data/clean/games.csv):

* RQ1: positive-review share by price band
* RQ2: tags and Early Access status linked to the highest and lowest
  positive-review share
* RQ3: indie games' share and median rating by release year
* RQ4: machine learning models that predict whether a game is rated
  at least 80% positive, and which features matter most

Medians are compared with bootstrap confidence intervals and
Mann-Whitney U / Kruskal-Wallis tests (scipy). Models are tuned with
scikit-learn's GridSearchCV.

Outputs:
* results/analysis_summary.txt: every number used in the final report
* results/model_results.csv:    test-set scores for each model
* figures/final*.png:           the final report's figures

Usage:
    python analysis.py
"""

import os
import warnings

import matplotlib
import numpy as np
import pandas as pd
import sklearn
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import clean

matplotlib.use('Agg')  # write image files without opening windows
import matplotlib.pyplot as plt  # noqa: E402

GAMES_PATH = os.path.join(clean.CLEAN_DIR, 'games.csv')
FIG_DIR = os.path.join(clean.HERE, 'figures')
RESULTS_DIR = os.path.join(clean.HERE, 'results')

SEED = 163                # fixed so every run gives the same results
N_BOOT = 2000             # bootstrap resamples for confidence intervals
MIN_GAMES_PER_TAG = 100   # RQ2 only ranks tags on at least this many games
YEARS = (2010, 2025)      # RQ3 release years
MODEL_MIN_REVIEWS = 500   # RQ4 uses games with at least this many reviews
MAX_LANGUAGES = 30        # RQ4 caps num_languages (see EDA)
N_TAG_FEATURES = 100      # RQ4 uses the 100 most common tags as features

# Silence scikit-learn's notices about logistic regression settings that
# are changing between versions; l1_logistic_regression() handles both.
warnings.filterwarnings('ignore', module='sklearn.linear_model')

BLUE, ORANGE, RED, GREEN, GRAY = ('#4C72B0', '#DD8452', '#C44E52',
                                  '#55A868', '#8C8C8C')


# ---------------------------------------------------------------------
# Loading and shared statistics
# ---------------------------------------------------------------------

def load_games(path=GAMES_PATH):
    """
    Reads the merged games table, restores its true/false columns (which
    CSV stores as text when values are missing), and returns only games
    with at least clean.MIN_REVIEWS reviews.
    """
    games = pd.read_csv(path)
    for column in ['is_indie', 'is_early_access']:
        games[column] = games[column].map({True: True, False: False,
                                           'True': True, 'False': False})
    return clean.filter_min_reviews(games)


def bootstrap_median_ci(values, n_boot=N_BOOT, seed=SEED):
    """
    Returns (median, low, high): the median of values and a 95% bootstrap
    confidence interval for it, from n_boot resamples with replacement.
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True)
    medians = np.median(samples, axis=1)
    return (float(np.median(values)), float(np.percentile(medians, 2.5)),
            float(np.percentile(medians, 97.5)))


def bootstrap_median_diff(a, b, n_boot=N_BOOT, seed=SEED):
    """
    Returns (difference, low, high): median(a) - median(b) and a 95%
    bootstrap confidence interval for that difference. If the interval
    does not contain 0, the difference is unlikely to be due to which
    games happened to be sampled.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    diffs = (np.median(rng.choice(a, size=(n_boot, len(a))), axis=1)
             - np.median(rng.choice(b, size=(n_boot, len(b))), axis=1))
    return (float(np.median(a) - np.median(b)),
            float(np.percentile(diffs, 2.5)),
            float(np.percentile(diffs, 97.5)))


def pct(x):
    """Formats a share (0 to 1) as a percentage with one decimal."""
    return f'{x * 100:.1f}%'


def pts(x):
    """Formats a difference of shares as signed percentage points."""
    return f'{x * 100:+.1f} pts'


def save_figure(fig, filename):
    """Saves fig to FIG_DIR/filename and closes it."""
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, filename), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------
# RQ1: price bands
# ---------------------------------------------------------------------

def price_band_table(games):
    """
    Returns a DataFrame indexed by price band (in clean.PRICE_BANDS order)
    with each band's game count, median pct_positive, and 95% bootstrap
    confidence interval for the median.
    """
    rows = []
    for band in clean.PRICE_BANDS:
        values = games.loc[games['price_band'] == band, 'pct_positive']
        median, low, high = bootstrap_median_ci(values)
        rows.append({'price_band': band, 'count': len(values),
                     'median': median, 'ci_low': low, 'ci_high': high})
    return pd.DataFrame(rows).set_index('price_band')


def rq1(games):
    """
    Compares pct_positive across price bands and returns summary lines.
    Draws figures/final1_price_bands.png.
    """
    table = price_band_table(games)
    free = games.loc[games['price_band'] == 'Free', 'pct_positive']
    paid = games.loc[games['price_band'] != 'Free', 'pct_positive']
    diff, low, high = bootstrap_median_diff(free, paid)
    mwu = stats.mannwhitneyu(free, paid, alternative='less')
    groups = [games.loc[games['price_band'] == b, 'pct_positive']
              for b in clean.PRICE_BANDS]
    kruskal = stats.kruskal(*groups)
    lines = ['## RQ1: price bands',
             table.round(4).to_string(),
             f'Free vs paid median difference: {pts(diff)} '
             f'(95% CI {pts(low)} to {pts(high)})',
             f'Mann-Whitney U (free < paid): U={mwu.statistic:.0f}, '
             f'p={mwu.pvalue:.2e}',
             f'Kruskal-Wallis across 4 bands: H={kruskal.statistic:.1f}, '
             f'p={kruskal.pvalue:.2e}']
    for band in clean.PRICE_BANDS[1:]:
        values = games.loc[games['price_band'] == band, 'pct_positive']
        d, lo, hi = bootstrap_median_diff(values, free)
        lines.append(f'{band} minus Free: {pts(d)} (95% CI {pts(lo)} to '
                     f'{pts(hi)})')
    best = games.loc[games['price_band'] == '$10-$29.99', 'pct_positive']
    for band in ['Under $10', '$30+']:
        values = games.loc[games['price_band'] == band, 'pct_positive']
        d, lo, hi = bootstrap_median_diff(best, values)
        lines.append(f'$10-$29.99 minus {band}: {pts(d)} (95% CI '
                     f'{pts(lo)} to {pts(hi)})')

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(table))
    ax.errorbar(x, table['median'] * 100,
                yerr=[(table['median'] - table['ci_low']) * 100,
                      (table['ci_high'] - table['median']) * 100],
                fmt='o', color=BLUE, ecolor=BLUE, capsize=6, markersize=8)
    for i, (median, count) in enumerate(zip(table['median'],
                                            table['count'])):
        ax.annotate(f'{median * 100:.1f}%\n(n={count:,})',
                    (i, median * 100), textcoords='offset points',
                    xytext=(14, -6), fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([b.replace('$', r'\$') for b in table.index])
    ax.set_xlim(-0.5, len(table) - 0.2)
    ax.set_title('Median positive-review share by price band\n'
                 '(error bars: 95% bootstrap confidence intervals)')
    ax.set_xlabel('Price band (full price, USD)')
    ax.set_ylabel('Median positive reviews (%)')
    save_figure(fig, 'final1_price_bands.png')
    lines.append('')
    return lines


# ---------------------------------------------------------------------
# RQ2: tags and Early Access
# ---------------------------------------------------------------------

def tag_medians(games, min_games=MIN_GAMES_PER_TAG):
    """
    Returns a DataFrame with one row per tag found on at least min_games
    games: the number of games with the tag and their median
    pct_positive, sorted from lowest median to highest.
    """
    exploded = games[['tags', 'pct_positive']].assign(
        tag=games['tags'].fillna('').str.split(clean.SEP)).explode('tag')
    exploded = exploded[exploded['tag'] != '']
    table = exploded.groupby('tag')['pct_positive'].agg(['count', 'median'])
    table = table[table['count'] >= min_games]
    return table.sort_values(['median', 'count'])


def rq2(games):
    """
    Ranks tags by median pct_positive, compares Early Access games with
    released games, and returns summary lines. Draws
    figures/final2_tags.png.
    """
    table = tag_medians(games)
    overall = games['pct_positive'].median()
    ends = pd.concat([table.head(10), table.tail(10)])
    rows = []
    has_tag = games['tags'].fillna('').str.split(clean.SEP)
    for tag in ends.index:
        values = games.loc[has_tag.apply(lambda tags: tag in tags),
                           'pct_positive']
        median, low, high = bootstrap_median_ci(values)
        rows.append({'tag': tag, 'count': len(values), 'median': median,
                     'ci_low': low, 'ci_high': high})
    ends = pd.DataFrame(rows).set_index('tag')

    known = games[games['is_early_access'].notna()]
    early = known.loc[known['is_early_access'] == True,  # noqa: E712
                      'pct_positive']
    released = known.loc[known['is_early_access'] == False,  # noqa: E712
                         'pct_positive']
    diff, low, high = bootstrap_median_diff(early, released)
    mwu = stats.mannwhitneyu(early, released, alternative='less')

    lines = [f'## RQ2: {len(table)} tags on >= {MIN_GAMES_PER_TAG} games; '
             f'overall median {pct(overall)}',
             'Lowest 10 and highest 10 (with 95% bootstrap CIs):',
             ends.round(4).to_string(),
             f'Early Access (n={len(early)}) median {pct(early.median())} '
             f'vs released (n={len(released)}) '
             f'{pct(released.median())}: {pts(diff)} (95% CI {pts(low)} '
             f'to {pts(high)})',
             f'Mann-Whitney U (Early Access < released): p={mwu.pvalue:.2e}',
             '']

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    y = np.arange(len(ends))
    colors = [RED] * 10 + [GREEN] * 10
    ax.errorbar(ends['median'] * 100, y,
                xerr=[(ends['median'] - ends['ci_low']) * 100,
                      (ends['ci_high'] - ends['median']) * 100],
                fmt='none', ecolor=GRAY, capsize=3)
    ax.scatter(ends['median'] * 100, y, c=colors, s=45, zorder=3)
    ax.axvline(overall * 100, color=GRAY, linestyle='--',
               label=f'All games ({overall * 100:.1f}%)')
    ax.set_yticks(y)
    ax.set_yticklabels([f'{t} (n={n})' for t, n
                        in zip(ends.index, ends['count'])])
    ax.set_title('Tags with the lowest (red) and highest (green) median\n'
                 'positive-review share (95% bootstrap CIs)')
    ax.set_xlabel('Median positive reviews (%)')
    ax.legend(loc='lower right')
    save_figure(fig, 'final2_tags.png')
    return lines


# ---------------------------------------------------------------------
# RQ3: indie trend
# ---------------------------------------------------------------------

def indie_by_year(games, years=YEARS):
    """
    Returns a DataFrame indexed by release year (within years, inclusive)
    with the number of indie and non-indie games, the indie share, and
    the median pct_positive of each group. Games whose indie status or
    release year is unknown are left out.
    """
    known = games[games['is_indie'].notna()
                  & games['release_year'].between(*years)]
    rows = []
    for year, group in known.groupby('release_year'):
        indie = group.loc[group['is_indie'] == True,  # noqa: E712
                          'pct_positive']
        other = group.loc[group['is_indie'] == False,  # noqa: E712
                          'pct_positive']
        rows.append({'year': int(year), 'n_indie': len(indie),
                     'n_other': len(other),
                     'indie_share': len(indie) / len(group),
                     'indie_median': indie.median(),
                     'other_median': other.median()})
    return pd.DataFrame(rows).set_index('year')


def overtake_year(table):
    """
    Returns the first year from which indie games' median is at least
    the non-indie median in every later year of table, or None if the
    last year has indie games behind.
    """
    ahead = table['indie_median'] >= table['other_median']
    year = None
    for current, is_ahead in ahead.items():
        if is_ahead and year is None:
            year = current
        elif not is_ahead:
            year = None
    return year


def rq3(games):
    """
    Measures indie games' share and median rating by release year and
    returns summary lines. Draws figures/final3_indie.png.
    """
    table = indie_by_year(games)
    since = overtake_year(table)
    recent = games[games['release_year'] >= since] if since else games
    indie = recent.loc[recent['is_indie'] == True,  # noqa: E712
                       'pct_positive']
    other = recent.loc[recent['is_indie'] == False,  # noqa: E712
                       'pct_positive']
    diff, low, high = bootstrap_median_diff(indie, other)
    # Robustness check: drop the block of appids that EDA found was
    # over-represented in 2016 and see whether the answer changes.
    trimmed = games[~games['appid'].between(450000, 500000)]
    trimmed_since = overtake_year(indie_by_year(trimmed))

    lines = ['## RQ3: indie games by release year',
             table.round(3).to_string(),
             f'Indie median >= non-indie every year since: {since}',
             f'Games released {since}-{YEARS[1]}: indie (n={len(indie)}) '
             f'{pct(indie.median())} vs non-indie (n={len(other)}) '
             f'{pct(other.median())}: {pts(diff)} (95% CI {pts(low)} to '
             f'{pts(high)})',
             f'Without appids 450,000-500,000, the overtake year is: '
             f'{trimmed_since}', '']

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True,
                                      gridspec_kw={'height_ratios': [1, 2]})
    top.plot(table.index, table['indie_share'] * 100, marker='o',
             color=ORANGE)
    top.set_ylabel('Indie share (%)')
    top.set_title('Indie games: share of the sample (top) and median '
                  'rating (bottom)')
    bottom.plot(table.index, table['other_median'] * 100, marker='o',
                color=BLUE, label='Not indie')
    bottom.plot(table.index, table['indie_median'] * 100, marker='o',
                color=ORANGE, label='Indie')
    if since:
        bottom.axvspan(since - 0.5, YEARS[1] + 0.5, color=ORANGE,
                       alpha=0.08, label=f'Indie ahead every year '
                                         f'since {since}')
    bottom.set_ylabel('Median positive reviews (%)')
    bottom.set_xlabel('Release year')
    bottom.legend(loc='lower left')
    save_figure(fig, 'final3_indie.png')
    return lines


# ---------------------------------------------------------------------
# RQ4: predicting a hit
# ---------------------------------------------------------------------

def build_features(games, n_tags=N_TAG_FEATURES,
                   min_reviews=MODEL_MIN_REVIEWS):
    """
    Returns (X, y) for RQ4. Uses games with at least min_reviews reviews
    and known release year and Early Access status. y is 1 when
    pct_positive >= clean.VERY_POSITIVE_PCT. X holds only information
    known before release: price, free flag, languages (capped at
    MAX_LANGUAGES), release year, Mac and Linux support, age rating,
    Early Access status, and indicator columns for the n_tags most common
    tags. Review counts, owners, and playtime are left out because they
    are measured after release.
    """
    data = games[(games['total_reviews'] >= min_reviews)
                 & games['release_year'].notna()
                 & games['is_early_access'].notna()].reset_index(drop=True)
    X = pd.DataFrame({
        'price': data['price'],
        'is_free': data['is_free'].astype(int),
        'num_languages': data['num_languages'].clip(upper=MAX_LANGUAGES),
        'release_year': data['release_year'],
        'mac': data['mac'].astype(int),
        'linux': data['linux'].astype(int),
        'required_age': data['required_age'],
        'is_early_access': data['is_early_access'].astype(int),
    })
    X = pd.concat([X, clean.tag_indicators(data, n=n_tags)], axis=1)
    y = (data['pct_positive'] >= clean.VERY_POSITIVE_PCT).astype(int)
    return X, y


def l1_logistic_regression():
    """
    Returns an L1-regularized logistic regression that works on every
    scikit-learn version: version 1.8 replaced penalty='l1' with
    l1_ratio=1, and later versions removed penalty entirely.
    """
    major, minor = (int(part) for part in sklearn.__version__.split('.')[:2])
    if (major, minor) >= (1, 8):
        return LogisticRegression(l1_ratio=1, solver='liblinear',
                                  max_iter=2000)
    return LogisticRegression(penalty='l1', solver='liblinear',
                              max_iter=2000)


def model_grids():
    """
    Returns a dict mapping each model's name to (estimator, parameter
    grid) for GridSearchCV.
    """
    return {
        'Logistic regression (L1)': (
            make_pipeline(StandardScaler(), l1_logistic_regression()),
            {'logisticregression__C': [0.01, 0.1, 1, 10]}),
        'Random forest': (
            RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {'n_estimators': [100, 300, 500],
             'max_depth': [5, 10, 20, None]}),
        'Gradient boosting': (
            HistGradientBoostingClassifier(random_state=SEED),
            {'learning_rate': [0.03, 0.1],
             'max_iter': [100, 300],
             'max_leaf_nodes': [15, 31]}),
    }


def score(y_true, predicted, probability):
    """
    Returns a dict with the F1 score, balanced accuracy, and ROC AUC of
    a model's predictions.
    """
    return {'f1': f1_score(y_true, predicted),
            'balanced_accuracy': balanced_accuracy_score(y_true, predicted),
            'roc_auc': roc_auc_score(y_true, probability)}


def bootstrap_score_ci(y_true, probability, metric, n_boot=N_BOOT,
                       seed=SEED):
    """
    Returns a 95% bootstrap confidence interval (low, high) for
    metric(y_true, probability) on the test set.
    """
    y_true = np.asarray(y_true)
    probability = np.asarray(probability)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        index = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[index])) == 2:
            values.append(metric(y_true[index], probability[index]))
    return (float(np.percentile(values, 2.5)),
            float(np.percentile(values, 97.5)))


def rq4(games):
    """
    Trains and tunes the RQ4 models, compares them with a majority-class
    baseline on a held-out test set, finds the most important features,
    and returns summary lines. Draws figures/final4_models.png and
    figures/final5_importance.png and writes results/model_results.csv.
    """
    X, y = build_features(games)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    lines = [f'## RQ4: {len(X)} games x {X.shape[1]} features; '
             f'{pct(y.mean())} are >= 80% positive',
             f'Train {len(X_train)}, test {len(X_test)}']

    baseline = DummyClassifier(strategy='most_frequent').fit(X_train,
                                                             y_train)
    results = {'Majority baseline': score(
        y_test, baseline.predict(X_test),
        baseline.predict_proba(X_test)[:, 1])}
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fitted = {}
    for name, (estimator, grid) in model_grids().items():
        search = GridSearchCV(estimator, grid, scoring='roc_auc', cv=folds,
                              n_jobs=-1)
        search.fit(X_train, y_train)
        fitted[name] = search
        model = search.best_estimator_
        results[name] = score(y_test, model.predict(X_test),
                              model.predict_proba(X_test)[:, 1])
        results[name]['cv_roc_auc'] = search.best_score_
        lines.append(f'{name}: best params {search.best_params_}, '
                     f'CV ROC AUC {search.best_score_:.3f}')
    table = pd.DataFrame(results).T
    os.makedirs(RESULTS_DIR, exist_ok=True)
    table.round(4).to_csv(os.path.join(RESULTS_DIR, 'model_results.csv'),
                          index_label='model')
    lines += ['Test-set scores:', table.round(3).to_string()]

    # The best model is chosen by cross-validation, not by the test set.
    best_name = max(fitted, key=lambda n: fitted[n].best_score_)
    best = fitted[best_name].best_estimator_
    probability = best.predict_proba(X_test)[:, 1]
    auc_low, auc_high = bootstrap_score_ci(y_test, probability,
                                           roc_auc_score)
    lines.append(f'Best model by CV: {best_name}; test ROC AUC 95% CI '
                 f'{auc_low:.3f} to {auc_high:.3f}')

    importance = permutation_importance(
        best, X_test, y_test, scoring='roc_auc', n_repeats=20,
        random_state=SEED, n_jobs=-1)
    ranked = pd.DataFrame({'mean': importance.importances_mean,
                           'std': importance.importances_std},
                          index=X.columns).sort_values('mean',
                                                       ascending=False)
    lines += ['Permutation importance (drop in test ROC AUC), top 15:',
              ranked.head(15).round(4).to_string()]

    logistic = fitted['Logistic regression (L1)'].best_estimator_
    coefs = pd.Series(logistic[-1].coef_[0], index=X.columns)
    nonzero = coefs[coefs != 0].sort_values()
    lines += [f'L1 logistic regression: {len(nonzero)} of {len(coefs)} '
              f'features kept; most negative and most positive '
              f'(standardized):',
              nonzero.head(8).round(3).to_string(),
              nonzero.tail(8).round(3).to_string(), '']

    plot_models(table)
    plot_importance(ranked.head(10), best_name)
    return lines


def plot_models(table):
    """
    Draws a grouped bar chart of each model's test-set F1, balanced
    accuracy, and ROC AUC to figures/final4_models.png.
    """
    metrics = {'f1': 'F1', 'balanced_accuracy': 'Balanced accuracy',
               'roc_auc': 'ROC AUC'}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.2
    x = np.arange(len(metrics))
    for i, (name, row) in enumerate(table.iterrows()):
        values = [row[m] for m in metrics]
        bars = ax.bar(x + (i - 1.5) * width, values, width, label=name,
                      color=[GRAY, BLUE, ORANGE, GREEN][i])
        ax.bar_label(bars, fmt='%.2f', fontsize=8, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics.values())
    ax.set_ylim(0, 1.25)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel('Test-set score')
    ax.set_title('Model scores on the held-out test set')
    ax.legend(fontsize=8, ncol=4, loc='upper center')
    save_figure(fig, 'final4_models.png')


def plot_importance(top, model_name):
    """
    Draws a horizontal bar chart of the top features' permutation
    importance to figures/final5_importance.png.
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    top = top.iloc[::-1]
    names = {'release_year': 'Release year', 'mac': 'Mac support',
             'linux': 'Linux support', 'price': 'Price',
             'num_languages': 'Languages (capped at 30)',
             'is_free': 'Free to play (Store flag)',
             'is_early_access': 'Early Access (Store genre)',
             'required_age': 'Age rating'}
    labels = [names.get(n, n.replace('tag_', 'Tag: ')) for n in top.index]
    ax.barh(labels, top['mean'], xerr=top['std'], color=BLUE,
            ecolor=GRAY, capsize=3)
    ax.set_title(f'Top 10 features by permutation importance\n'
                 f'({model_name}, test set)')
    ax.set_xlabel('Drop in ROC AUC when the feature is shuffled')
    save_figure(fig, 'final5_importance.png')


def main():
    games = load_games()
    lines = ['# Steam final analysis', '',
             f'Analysis set: {len(games)} games with >= '
             f'{clean.MIN_REVIEWS} reviews', '']
    lines += rq1(games)
    lines += rq2(games)
    lines += rq3(games)
    lines += rq4(games)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, 'analysis_summary.txt')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f'Wrote {path} and the final figures in {FIG_DIR}/')


if __name__ == '__main__':
    main()