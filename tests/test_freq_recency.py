import numpy as np

from freq_recency import freq_recency_scorer, validation_targets
from test_next_track import toy_seq

HOUR = 3600


def test_recent_and_frequent_tracks_rank_first():
    # history: track 1 twice long ago, track 2 once just now, track 3 never; padding (0) ignored
    x = np.array([[0, 1, 1, 2]])
    ts = np.array([[0, 0, 10 * HOUR, 99 * HOUR, 100 * HOUR]])
    counts = np.array([5, 1, 0])  # catalog positions 0..2 = ids 1..3
    scores, gate = freq_recency_scorer(counts, tau=HOUR, floor=0.0)(x, ts)
    assert gate is None
    assert scores[0, 2] > scores[0, 1] > scores[0, 3]  # recency wins at a short tau
    scores, _ = freq_recency_scorer(counts, tau=HOUR, floor=1.0)(x, ts)
    assert scores[0, 1] > scores[0, 2]  # with a large floor, two plays beat one recent play


def test_unplayed_tracks_only_break_ties_by_popularity():
    x = np.array([[0, 0, 0, 1]])
    ts = np.array([[0, 0, 0, 0, HOUR]])
    scores, _ = freq_recency_scorer(np.array([1, 3, 2]), tau=HOUR, floor=0.0)(x, ts)
    assert scores[0, 1] > 0.3  # the played track
    assert 0 < scores[0, 3] < scores[0, 2] < 1e-5  # never played: tiny, ordered by training plays


def test_validation_targets_come_from_the_validation_split():
    seq = toy_seq()
    pos = validation_targets(seq)
    assert (seq["split"][pos] == 1).all() and list(pos) == [3, 9]
