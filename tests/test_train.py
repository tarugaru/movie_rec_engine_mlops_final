"""Leakage guards for the train-only feature construction in src/train.py (tiny synthetic data, no training)."""
import numpy as np
import pandas as pd
import pytest

import train

DF = pd.DataFrame({"user_id": [1, 1, 1, 1, 2, 2], "movie_id": [1, 2, 3, 4, 1, 2],
                   "rating": [5, 1, 3, 4, 2, 5], "timestamp": 1_000_000_000})


def test_oof_stats_exclude_own_fold():
    fold = np.array([0, 0, 1, 1, 0, 1])
    st = train.oof_stats(DF, ["user_id"], fold)
    # row 0 (user 1, fold 0): only user-1 rows in fold 1 count -> ratings 3 and 4
    assert (st.n[0], st.s[0]) == (2, 7)
    # row 2 (user 1, fold 1): only user-1 rows in fold 0 -> ratings 5 and 1
    assert (st.n[2], st.s[2]) == (2, 6)
    # user 2 has one row per fold: each row sees only the other one
    assert (st.n[4], st.s[4]) == (1, 5) and (st.n[5], st.s[5]) == (1, 2)


def test_oof_never_contains_own_rating_when_single_fold_per_row():
    fold = np.arange(len(DF))                      # every row its own fold == leave-one-out
    st = train.oof_stats(DF, ["user_id"], fold)
    own = DF.rating.to_numpy()
    totals = DF.groupby("user_id").rating.transform("sum").to_numpy()
    assert np.allclose(st.s, totals - own)


def test_full_stats_use_only_train_rows_and_zero_for_unseen():
    val = pd.DataFrame({"user_id": [1, 99], "movie_id": [1, 1], "rating": [1, 1]})
    st = train.full_stats(val, DF, ["user_id"])
    assert (st.n[0], st.s[0]) == (4, 13)          # user 1 train ratings only (val label ignored)
    assert (st.n[1], st.s[1]) == (0, 0)           # unseen user -> no information


def test_finish_shrinks_to_global_mean_when_no_data():
    st = pd.DataFrame({"s": [0.0], "ss": [0.0], "p": [0.0], "n": [0.0]})
    f = train.finish(st, mu=3.6, pos_mu=0.57, prefix="u")
    assert f.u_mean[0] == pytest.approx(3.6) and f.u_pos[0] == pytest.approx(0.57)
