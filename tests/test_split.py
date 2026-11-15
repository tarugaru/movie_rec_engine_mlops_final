import numpy as np
import pandas as pd
import pytest

import split_data


def make_ratings(counts, seed=0):
    """counts: {user_id: n_ratings}. Distinct movies per user, random timestamps with some ties."""
    rng = np.random.default_rng(seed)
    rows = []
    for u, n in counts.items():
        movies = rng.permutation(500)[:n] + 1
        ts = rng.integers(1_000_000, 1_000_050, size=n)  # small range -> many ties
        rows += [(u, int(m), int(rng.integers(1, 6)), int(t)) for m, t in zip(movies, ts)]
    return pd.DataFrame(rows, columns=split_data.COLUMNS).sample(frac=1, random_state=seed)  # shuffled input


@pytest.fixture
def parts():
    r = make_ratings({1: 20, 2: 37, 3: 100, 4: 250})
    return r, split_data.split(r)


def test_partition_is_exact(parts):
    r, (tr, va, te) = parts
    assert len(tr) + len(va) + len(te) == len(r)
    key = lambda d: set(zip(d.user_id, d.movie_id))
    assert key(tr) | key(va) | key(te) == key(r)
    assert not (key(tr) & key(va) or key(tr) & key(te) or key(va) & key(te))


def test_per_user_proportions(parts):
    r, (tr, va, te) = parts
    for u, n in r.groupby("user_id").size().items():
        assert (tr.user_id == u).sum() == int(np.floor(n * 0.8))
        assert (tr.user_id == u).sum() + (va.user_id == u).sum() == int(np.floor(n * 0.9))
        assert abs((va.user_id == u).sum() - n * 0.1) < 1.5


def test_every_user_in_all_splits_with_min_rows(parts):
    _, (tr, va, te) = parts
    for d in (tr, va, te):
        assert set(d.user_id) == {1, 2, 3, 4}
    assert va.groupby("user_id").size().min() >= 2 and te.groupby("user_id").size().min() >= 2


def test_chronological_no_leakage(parts):
    _, (tr, va, te) = parts
    split_data.check_no_leakage(tr, va, te)  # raises AssertionError on violation
    assert tr.groupby("user_id").timestamp.max().le(va.groupby("user_id").timestamp.min()).all()
    assert va.groupby("user_id").timestamp.max().le(te.groupby("user_id").timestamp.min()).all()


def test_deterministic_regardless_of_input_order():
    r = make_ratings({1: 40, 2: 60})
    a = split_data.split(r)
    b = split_data.split(r.sample(frac=1, random_state=42))
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x.reset_index(drop=True), y.reset_index(drop=True))


def test_timestamp_ties_broken_by_movie_id():
    r = pd.DataFrame({"user_id": 1, "movie_id": range(20, 0, -1), "rating": 3, "timestamp": 5})
    tr, va, te = split_data.split(r)
    assert list(tr.movie_id) == list(range(1, 17))
    assert list(va.movie_id) == [17, 18] and list(te.movie_id) == [19, 20]


def test_leakage_check_catches_violation(parts):
    _, (tr, va, te) = parts
    bad_va = va.assign(timestamp=0)  # val older than train
    with pytest.raises(AssertionError):
        split_data.check_no_leakage(tr, bad_va, te)
    with pytest.raises(AssertionError):
        split_data.check_no_leakage(tr, va, te.assign(user_id=999))  # unseen test user
