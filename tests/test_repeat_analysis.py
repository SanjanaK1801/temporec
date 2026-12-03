import numpy as np

from repeat_analysis import bootstrap_mean, recently_played_ranks, user_replay_rates
from test_next_track import TARGETS, toy_seq


def test_replay_rate_uses_only_plays_before_the_test_period():
    # listener 0 before test: tracks 0 1 0 2 -> one replay in 4; listener 1: 2 2 3 -> one in 3
    assert np.allclose(user_replay_rates(toy_seq()), [1 / 4, 1 / 3])


def test_recently_played_ranks_by_latest_play_and_never_hits_unplayed_tracks():
    ranks = recently_played_ranks(toy_seq(), TARGETS, max_len=10)
    # position 5 (track 1): latest distinct plays before it are 3, 2, 0, 1 -> rank 4
    # position 10 (track 4): listener 1 played only 2 distinct tracks, and never track 4 -> no rank
    assert ranks[1] == 4
    assert np.isinf(ranks[3])


def test_bootstrap_keeps_listeners_together():
    values = np.array([1.0, 1.0, 1.0, 0.0])
    est, lo, hi = bootstrap_mean(values, np.array([0, 0, 0, 1]), n=500)
    assert est == 0.75 and lo <= est <= hi
    est, lo, hi = bootstrap_mean(np.ones(4), np.array([0, 0, 1, 1]), n=50)
    assert est == lo == hi == 1.0
