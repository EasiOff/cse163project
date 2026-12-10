"""
Antony Feng Hao Chong
Section: AG
CSE 163

Tests for analysis.py. Each function is run on a small hand-made table
whose correct answer can be worked out by hand.

Usage:
    python test_analysis.py      (or: python -m pytest test_analysis.py)
"""

import numpy as np
import pandas as pd

import analysis


def _games(rows):
    """
    Returns a games table with the columns analysis.py needs, built from
    a list of dicts that override the defaults below.
    """
    default = {'appid': 1, 'pct_positive': 0.9, 'total_reviews': 1000,
               'price': 9.99, 'is_free': False, 'price_band': 'Under $10',
               'num_languages': 5, 'release_year': 2020, 'mac': False,
               'linux': False, 'required_age': 0, 'is_early_access': False,
               'is_indie': True, 'tags': 'Indie|Cute', 'positive': 900,
               'negative': 100, 'owners_low': 0, 'owners_high': 20000,
               'average_forever': 10}
    return pd.DataFrame([{**default, **row} for row in rows])


def test_bootstrap_median_ci():
    median, low, high = analysis.bootstrap_median_ci([0.5] * 20)
    assert median == low == high == 0.5
    median, low, high = analysis.bootstrap_median_ci([1, 2, 3, 4, 5])
    assert median == 3
    assert 1 <= low <= 3 <= high <= 5


def test_bootstrap_median_diff():
    diff, low, high = analysis.bootstrap_median_diff([0.9] * 10,
                                                     [0.7] * 10)
    assert np.isclose(diff, 0.2) and np.isclose(low, 0.2)
    assert np.isclose(high, 0.2)
    diff, low, high = analysis.bootstrap_median_diff([1, 2, 3], [10, 11])
    assert diff == -8.5 and high < 0


def test_price_band_table():
    games = _games([{'price_band': 'Free', 'pct_positive': 0.6},
                    {'price_band': 'Free', 'pct_positive': 0.8},
                    {'price_band': 'Under $10', 'pct_positive': 0.9},
                    {'price_band': '$10-$29.99', 'pct_positive': 0.95},
                    {'price_band': '$30+', 'pct_positive': 0.85}])
    table = analysis.price_band_table(games)
    assert list(table.index) == ['Free', 'Under $10', '$10-$29.99', '$30+']
    assert table['count'].tolist() == [2, 1, 1, 1]
    assert np.isclose(table.loc['Free', 'median'], 0.7)


def test_tag_medians():
    games = _games([{'tags': 'A|B', 'pct_positive': 0.9},
                    {'tags': 'A', 'pct_positive': 0.7},
                    {'tags': 'B', 'pct_positive': 0.5},
                    {'tags': 'C', 'pct_positive': 1.0}])
    table = analysis.tag_medians(games, min_games=2)
    # C is on only one game, so it is left out; B (0.7) sorts before A.
    assert list(table.index) == ['B', 'A']
    assert table['count'].tolist() == [2, 2]
    assert np.isclose(table.loc['A', 'median'], 0.8)


def test_indie_by_year_and_overtake():
    games = _games([
        {'release_year': 2015, 'is_indie': True, 'pct_positive': 0.9},
        {'release_year': 2015, 'is_indie': False, 'pct_positive': 0.8},
        {'release_year': 2016, 'is_indie': True, 'pct_positive': 0.7},
        {'release_year': 2016, 'is_indie': False, 'pct_positive': 0.8},
        {'release_year': 2017, 'is_indie': True, 'pct_positive': 0.9},
        {'release_year': 2017, 'is_indie': False, 'pct_positive': 0.6},
        {'release_year': 2017, 'is_indie': np.nan, 'pct_positive': 0.1},
        {'release_year': 2009, 'is_indie': True, 'pct_positive': 0.1}])
    table = analysis.indie_by_year(games, years=(2010, 2025))
    assert list(table.index) == [2015, 2016, 2017]   # 2009 is out of range
    assert table.loc[2017, 'n_indie'] == 1           # unknown is left out
    assert table.loc[2016, 'indie_share'] == 0.5
    # Indie led in 2015, fell behind in 2016, and leads again from 2017.
    assert analysis.overtake_year(table) == 2017
    behind = table.copy()
    behind.loc[2017, 'indie_median'] = 0.5
    assert analysis.overtake_year(behind) is None


def test_build_features():
    games = _games([
        {'appid': 1, 'pct_positive': 0.85, 'num_languages': 103},
        {'appid': 2, 'pct_positive': 0.75, 'is_free': True},
        {'appid': 3, 'pct_positive': 0.95, 'total_reviews': 100},
        {'appid': 4, 'pct_positive': 0.95, 'release_year': np.nan}])
    X, y = analysis.build_features(games, n_tags=2)
    # Game 3 has too few reviews and game 4 has no release year.
    assert len(X) == 2 and y.tolist() == [1, 0]
    assert X['num_languages'].tolist() == [analysis.MAX_LANGUAGES, 5]
    assert X['is_free'].tolist() == [0, 1]
    assert {'tag_Indie', 'tag_Cute'} <= set(X.columns)
    # Nothing measured after release may be a feature.
    for leak in ['positive', 'negative', 'total_reviews', 'pct_positive',
                 'owners_low', 'owners_high', 'average_forever']:
        assert leak not in X.columns


def test_score():
    perfect = analysis.score([0, 1, 1, 0], [0, 1, 1, 0],
                             [0.1, 0.9, 0.8, 0.2])
    assert perfect == {'f1': 1.0, 'balanced_accuracy': 1.0, 'roc_auc': 1.0}
    majority = analysis.score([0, 1, 1, 1], [1, 1, 1, 1],
                              [0.5, 0.5, 0.5, 0.5])
    assert majority['balanced_accuracy'] == 0.5
    assert majority['roc_auc'] == 0.5
    assert np.isclose(majority['f1'], 6 / 7)


def main():
    tests = [value for name, value in globals().items()
             if name.startswith('test_') and callable(value)]
    for test in tests:
        test()
        print(f'passed {test.__name__}')
    print(f'All {len(tests)} tests passed.')


if __name__ == '__main__':
    main()
