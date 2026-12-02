import numpy as np
import pytest

from freq_recency import freq_recency_scorer
from local_time import country_zone, local_times, routine_scorer, transfer_bits

HOUR = 3600


def test_country_zones():
    assert country_zone("Germany") == ("Europe/Berlin", "single")
    assert country_zone("United Kingdom") == ("Europe/London", "single")  # Last.fm's name, not pytz's
    assert country_zone("United States") == ("America/New_York", "main")
    assert country_zone(np.nan) == (None, None) and country_zone("Atlantis") == (None, None)


def test_local_times_follow_each_listeners_zone_and_daylight_saving():
    winter, summer = 1_200_000_000, 1_215_000_000  # 2008-01-10 and 2008-07-02, UTC
    seq = {"time": np.array([winter, summer, winter]), "starts": np.array([0, 2]), "ends": np.array([2, 3])}
    t = local_times(seq, np.array(["Europe/Berlin", None], dtype=object))
    assert (t - seq["time"]).tolist() == [HOUR, 2 * HOUR, 0]


def test_routine_without_a_time_boost_is_frequency_and_recency():
    counts = np.array([5, 1, 9])
    x = np.array([[0, 1, 2, 3]])
    ts = np.array([[0, 0, 5 * HOUR, 30 * HOUR, 31 * HOUR]])
    plain, _ = freq_recency_scorer(counts, 86400.0, 0.01)(x, ts)
    routine, _ = routine_scorer(counts, 0, 0, 0)(x, ts)
    assert routine[0].tolist() == pytest.approx(plain[0].tolist())


def test_routine_boosts_plays_from_the_same_time_of_day():
    # track 1 played at the request's hour of day, track 2 twelve hours off; no recency decay
    x = np.array([[1, 2]])
    ts = np.array([[2 * 86400, 2 * 86400 + 12 * HOUR, 3 * 86400]])
    scores, _ = routine_scorer(np.ones(2), 1.0, 8, 0, tau=1e12)(x, ts)
    assert scores[0, 1] > 1.9 * scores[0, 2]


def test_transfer_is_positive_when_context_predicts_the_artist():
    context = np.array([0, 0, 1, 1] * 50)
    artist = np.array([0, 0, 1, 1] * 50)
    fit = np.arange(200) < 100
    assert transfer_bits(context, artist, fit, ~fit, 2, 2, m=1) > 0.9
    assert transfer_bits(context, artist, fit, ~fit, 2, 2, m=1e9) == pytest.approx(0, abs=1e-3)
