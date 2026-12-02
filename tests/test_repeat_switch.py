import json
import math

import numpy as np
import pytest
import torch

from next_track import catalog_ids
from repeat_switch import (DAY, SWITCH_FEATURES, auc, fit_logistic, fit_switch, full_history_strength, logistic,
                           standardize, switch_features, switch_probs, switched_scores)
from test_next_track import toy_seq

HOUR = 3600


def test_window_label_uses_the_last_plays_and_ever_label_the_whole_history():
    # position 5 replays track 1 (last played at position 1); position 10 is a new track for listener 1
    seq = toy_seq()
    f, y_window, y_ever = switch_features(seq, np.array([5, 10]), max_len=10)
    assert f.shape == (2, len(SWITCH_FEATURES))
    assert y_window.tolist() == [1, 0] and y_ever.tolist() == [1, 0]
    _, y_window, y_ever = switch_features(seq, np.array([5]), max_len=2)  # window = positions 3, 4
    assert y_window.tolist() == [0] and y_ever.tolist() == [1]


def test_features_see_only_the_listeners_own_past():
    f, _, _ = switch_features(toy_seq(), np.array([5]), max_len=10)
    row = dict(zip(SWITCH_FEATURES, f[0]))
    assert row["replay_all"] == pytest.approx(1 / 5)  # tracks 0 1 0 2 3: one replay
    assert row["log_minutes_since_last_play"] == pytest.approx(math.log1p(60))
    assert row["log_history_length"] == pytest.approx(math.log(5))


def test_full_history_strength_decays_with_age_and_skips_unplayed_tracks():
    # listener 0 before position 5: track 0 at 0 h and 2 h, track 1 at 1 h, 2 at 3 h, 3 at 4 h; request at 5 h
    strength, ever = full_history_strength(toy_seq(), np.array([5]), catalog_ids(5), 6, [DAY])
    s = strength[DAY][0]
    assert s[1].item() == pytest.approx(math.log1p(math.exp(-5 * HOUR / DAY) + math.exp(-3 * HOUR / DAY)))
    assert s[5].item() == 0 and not ever[0, 5]  # track 4 never played
    assert ever[0, 1:5].all() and not ever[0, 0]  # id 0 is padding


def test_switch_turns_bonuses_into_penalties_below_one_half():
    z = torch.zeros(1, 3)
    in_window = torch.tensor([[False, True, False]])
    strength = torch.tensor([[0.0, 0.0, 2.0]])
    up = switched_scores(z, in_window, strength, torch.ones(1, 1), torch.ones(1, 1), 1.0, 0.5)
    assert up.tolist() == [[0.0, 1.0, 1.0]]
    down = switched_scores(z, in_window, strength, torch.zeros(1, 1), torch.zeros(1, 1), 1.0, 0.5)
    assert down.tolist() == [[0.0, -1.0, -1.0]]
    off = switched_scores(z, in_window, strength, torch.full((1, 1), 0.5), torch.full((1, 1), 0.5), 1.0, 0.5)
    assert off.tolist() == [[0.0, 0.0, 0.0]]


def test_standardize_ignores_excluded_entries():
    z = standardize(torch.tensor([[float("-inf"), 1.0, 3.0]]))
    assert z[0, 0] == float("-inf")
    assert z[0, 1:].tolist() == pytest.approx([-1.0, 1.0])


def test_logistic_switch_and_auc():
    assert auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == 0.75
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 2)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.float32)
    p = logistic(X, *fit_logistic(X, y))
    assert auc(p, y) > 0.99 and ((p > 0.5) == (y == 1)).mean() > 0.95


def test_fitted_switch_round_trips_through_json():
    f, y_window, y_ever = switch_features(toy_seq(), np.array([4, 5, 6, 10]), max_len=10)
    switch = json.loads(json.dumps(fit_switch(f, y_window, y_ever)))
    p_window, p_ever = switch_probs(switch, f)
    assert p_window.shape == (4,) and ((0 < p_ever) & (p_ever < 1)).all()
