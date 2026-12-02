import dataclasses
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
import demo_core as dc  # noqa: E402
from test_temporec import fit  # noqa: E402


def fake_lastfm(monkeypatch, payload):
    monkeypatch.setattr(dc.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(json.dumps(payload).encode()))


def test_track_key_matches_the_pipeline_rule():
    assert dc.track_key("  Radiohead ", "Karma Police ") == "radiohead - karma police"


def test_recent_tracks_come_oldest_first_without_now_playing(monkeypatch):
    fake_lastfm(monkeypatch, {"recenttracks": {"track": [
        {"artist": {"#text": "Air"}, "name": "Playground Love", "@attr": {"nowplaying": "true"}},
        {"artist": {"#text": "Air"}, "name": "Sexy Boy", "date": {"uts": "200"}},
        {"artist": {"#text": "Coil"}, "name": "Scope", "date": {"uts": "100"}}]}})
    df = dc.fetch_recent_tracks("someone", "key")
    assert df.to_dict("list") == {"artist": ["Coil", "Air"], "title": ["Scope", "Sexy Boy"], "unix_ts": [100, 200]}


@pytest.mark.parametrize("code, message", [(6, "No Last.fm user"), (10, "API key isn't valid"), (17, "private")])
def test_lastfm_errors_are_explained(monkeypatch, code, message):
    fake_lastfm(monkeypatch, {"error": code, "message": "raw"})
    with pytest.raises(dc.LastfmError, match=message):
        dc.fetch_recent_tracks("someone", "key")


def catalog():
    artist = pd.Series({"air - sexy boy": "air", "air - la femme d'argent": "air", "coil - scope": "coil"})
    plays = pd.Series({"air - la femme d'argent": 9, "coil - scope": 5, "air - sexy boy": 3})
    return dc.Catalog(artist=artist, plays=plays, artist_plays=pd.Series({"air": 12, "coil": 5}))


def test_scrobbles_are_matched_to_the_catalog():
    scrobbles = pd.DataFrame({"artist": ["AIR", "Blur"], "title": ["Sexy Boy ", "Song 2"], "unix_ts": [1, 2]})
    out = dc.match_to_catalog(scrobbles, catalog())
    assert out["key"].tolist() == ["air - sexy boy", "blur - song 2"]
    assert out["in_catalog"].tolist() == [True, False]
    assert catalog().title("air - la femme d'argent") == "la femme d'argent"


def test_new_listener_history_interleaves_each_artists_top_tracks():
    h = dc.history_from_artists(["air", "coil"], catalog(), request_ts=10_000, per_artist=2)
    assert h["key"].tolist() == ["air - la femme d'argent", "coil - scope", "air - sexy boy"]
    assert h["unix_ts"].is_monotonic_increasing and h["unix_ts"].iloc[-1] < 10_000


def test_batch_is_left_padded_with_the_request_time_last():
    b = dc.make_batch(np.array([5, 6]), np.array([100, 200]), 300, "cpu")
    assert b["x"].shape == (1, dc.MAX_LEN) and b["unix_ts"].shape == (1, dc.MAX_LEN + 1)
    assert b["x"][0, -2:].tolist() == [5, 6] and (b["x"][0, :-2] == 0).all()
    assert b["unix_ts"][0, -3:].tolist() == [100, 200, 300] and b["unix_ts"][0, 0] == 100
    long = dc.make_batch(np.arange(1, 251), np.arange(1, 251), 999, "cpu")
    assert long["x"][0, 0] == 51  # only the last MAX_LEN plays


def test_recently_played_rank_only_counts_the_top_k():
    h = pd.DataFrame({"key": [f"t{i}" for i in range(12)], "in_catalog": True})
    assert dc.recently_played(h)[:2] == ["t11", "t10"]
    assert dc.recently_played_rank(h, "t11") == 1 and dc.recently_played_rank(h, "t0") is None


def test_recommend_and_rank_agree_and_the_slider_moves_replays(tmp_path):
    model = fit(tmp_path, time_embeddings=True, repeat_gate=True)
    id_map = model.data_preparator.item_id_map
    lm = dc.LoadedModel("temporec", model.lightning_model.torch_model.eval(), id_map.to_internal,
                        np.asarray(id_map.external_ids, dtype=object), model.data_preparator.n_item_extra_tokens, True,
                        max_len=model.session_max_len)
    history = pd.DataFrame({"key": ["t1", "t2", "t1", "t3"], "unix_ts": [0, 600, 1200, 1800], "in_catalog": True})
    recs, gate, n_known = dc.recommend(lm, history, 2400)
    assert len(recs) == 10 and n_known == 4 and 0 <= gate <= 1
    assert dc.rank_of(lm, history, 2400, recs[0]) == 1
    assert dc.rank_of(lm, history, 2400, "not a track") is None
    replays = [sum(r in {"t1", "t2", "t3"} for r in dc.recommend(lm, history, 2400, repeat_weight=w)[0]) for w in (0, 10)]
    assert replays[1] >= replays[0]


def fixed_switch(p_logit, l_hist):
    # p_window = p_ever = sigmoid(p_logit) whatever the history
    n = 9
    return {"features": [f"f{i}" for i in range(n)], "mean": [0.0] * n, "std": [1.0] * n,
            "p_window": ([0.0] * n, [p_logit]), "p_ever": ([0.0] * n, [p_logit]),
            "l_win": 0.0, "l_hist": l_hist, "tau_s": 86400.0, "max_len": 10}


def test_switch_lifts_past_tracks_when_a_replay_is_likely_and_sinks_them_otherwise(tmp_path):
    model = fit(tmp_path, time_embeddings=False, repeat_gate=False)
    id_map = model.data_preparator.item_id_map
    lm = dc.LoadedModel("hstu", model.lightning_model.torch_model.eval(), id_map.to_internal,
                        np.asarray(id_map.external_ids, dtype=object), model.data_preparator.n_item_extra_tokens, False,
                        max_len=model.session_max_len)
    history = pd.DataFrame({"key": ["t1", "t2", "t1", "t3"], "unix_ts": [0, 600, 1200, 1800], "in_catalog": True})
    played = {"t1", "t2", "t3"}
    replay_likely = dataclasses.replace(lm, switch=fixed_switch(10.0, 100.0))
    assert replay_likely.tunable
    assert set(dc.recommend(replay_likely, history, 2400)[0][:3]) == played
    explore = dataclasses.replace(lm, switch=fixed_switch(-10.0, 100.0))
    assert not played & set(dc.recommend(explore, history, 2400)[0])
    neutral = dataclasses.replace(lm, switch=fixed_switch(0.0, 100.0))  # p = 0.5: no bonus, HSTU's order
    assert dc.recommend(neutral, history, 2400)[0] == dc.recommend(lm, history, 2400)[0]
