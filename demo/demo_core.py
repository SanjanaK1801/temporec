"""Core of the live demo (demo/app.py): Last.fm scrobbles in, next-track recommendations out (TR-13).

A track is "artist - title" in lower case with spaces trimmed, the rule the data pipeline used, so
live scrobbles match the Last.fm 1K catalog (2005-2009, tracks with at least 5 plays). Times are UTC,
as in training. Models are loaded from their training checkpoints (src/load_checkpoint.py) and
scored with temporec.score_next, the scoring used in the evaluation. A model folder that also has a
switch.json (written by src/repeat_switch.py) adds TempoRec v2: the same HSTU re-ranked by the
learned repeat-or-explore switch over the listener's whole history.
"""
import dataclasses
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from load_checkpoint import load_checkpoint  # noqa: E402
from repeat_switch import history_features, standardize, switch_probs, switched_scores  # noqa: E402
from temporec import score_next  # noqa: E402

API_URL = "https://ws.audioscrobbler.com/2.0/"
MAX_LEN = 200


def track_key(artist: str, title: str) -> str:
    return f"{artist.strip().lower()} - {title.strip().lower()}"


# ---------------------------------------------------------------- catalog

@dataclass
class Catalog:
    artist: pd.Series      # track key -> artist (lower case)
    plays: pd.Series       # track key -> training plays, most played first
    artist_plays: pd.Series

    def title(self, key: str) -> str:
        a = self.artist.get(key, "")
        return key[len(a) + 3:] if a and key.startswith(a + " - ") else key

    def top_tracks(self, artist: str, n: int) -> list:
        keys = self.artist.index[self.artist.values == artist]
        return list(self.plays.reindex(keys).sort_values(ascending=False).index[:n])


def load_catalog(data_dir: str) -> Catalog:
    feats = pd.read_parquet(f"{data_dir}/item_features.parquet")
    artist = feats.set_index("id")["value"]
    plays = pd.read_parquet(f"{data_dir}/train.parquet", columns=["item_id"])["item_id"].value_counts()
    artist_plays = plays.groupby(artist.reindex(plays.index).values).sum().sort_values(ascending=False)
    return Catalog(artist=artist, plays=plays, artist_plays=artist_plays)


# ---------------------------------------------------------------- Last.fm API

class LastfmError(Exception):
    pass


LASTFM_ERRORS = {6: "No Last.fm user with that name.", 10: "The API key isn't valid.",
                 17: "This user's listening history is private."}


def fetch_recent_tracks(username: str, api_key: str, limit: int = MAX_LEN) -> pd.DataFrame:
    """The user's most recent scrobbles (oldest first): artist, title, unix seconds.

    Uses user.getRecentTracks. The track playing right now has no timestamp and is skipped.
    Nothing is stored: the username and the answer live only in memory."""
    query = urllib.parse.urlencode({"method": "user.getrecenttracks", "user": username, "api_key": api_key,
                                    "format": "json", "limit": min(limit, 200)})
    try:
        with urllib.request.urlopen(f"{API_URL}?{query}", timeout=15) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as e:
        try:
            data = json.load(e)
        except Exception:
            raise LastfmError(f"Last.fm answered with HTTP {e.code}") from e
    except urllib.error.URLError as e:
        raise LastfmError(f"Couldn't reach Last.fm: {e.reason}") from e
    if "error" in data:
        raise LastfmError(LASTFM_ERRORS.get(data["error"], data.get("message", "Last.fm error")))
    rows = []
    for t in data.get("recenttracks", {}).get("track", []):
        if "date" not in t:  # now playing
            continue
        artist = t["artist"].get("#text") or t["artist"].get("name", "")
        rows.append((artist, t.get("name", ""), int(t["date"]["uts"])))
    return pd.DataFrame(rows, columns=["artist", "title", "unix_ts"]).iloc[::-1].reset_index(drop=True)


def match_to_catalog(scrobbles: pd.DataFrame, catalog: Catalog) -> pd.DataFrame:
    """Add each scrobble's track key and whether the catalog has it."""
    out = scrobbles.copy()
    out["key"] = [track_key(a, t) for a, t in zip(out["artist"], out["title"])]
    out["in_catalog"] = out["key"].isin(catalog.artist.index)
    return out


def history_from_artists(artists: list, catalog: Catalog, request_ts: int, per_artist: int = 5) -> pd.DataFrame:
    """New-listener mode: the chosen artists' most played tracks, interleaved, as a recent history."""
    lists = [catalog.top_tracks(a, per_artist) for a in artists]
    keys = [k for group in zip(*[l + [None] * (per_artist - len(l)) for l in lists]) for k in group if k]
    ts = [request_ts - 240 * (len(keys) - i) for i in range(len(keys))]
    return pd.DataFrame({"key": keys, "unix_ts": ts, "in_catalog": True})


# ---------------------------------------------------------------- models

@dataclass
class LoadedModel:
    name: str
    backbone: torch.nn.Module
    to_internal: pd.Series      # track key -> model id
    external: np.ndarray        # model id -> track key
    n_skip: int
    has_gate: bool
    max_len: int = MAX_LEN      # the model's session_max_len
    switch: dict = None         # switch.json for TempoRec v2, else None

    @property
    def tunable(self) -> bool:
        """Whether the familiar/new slider applies (TempoRec's gate or v2's switch)."""
        return self.has_gate or self.switch is not None


def load_model(name: str, ckpt_path: str, device: str = "cpu") -> LoadedModel:
    model = load_checkpoint(ckpt_path, device)
    backbone = model.lightning_model.torch_model
    id_map = model.data_preparator.item_id_map
    return LoadedModel(name=name, backbone=backbone, to_internal=id_map.to_internal,
                       external=np.asarray(id_map.external_ids, dtype=object),
                       n_skip=model.data_preparator.n_item_extra_tokens,
                       has_gate=bool(getattr(backbone, "repeat_gate", False)), max_len=model.session_max_len)


def with_switch(lm: LoadedModel, switch_path) -> LoadedModel:
    """The same model re-ranked by a fitted switch (TempoRec v2), sharing its weights."""
    return dataclasses.replace(lm, name=lm.name + "+switch", switch=json.loads(Path(switch_path).read_text()))


def load_models(models_dir, device: str = "cpu") -> dict:
    """Every <models_dir>/<name>/best.ckpt, plus <name>+switch where a switch.json sits next to it."""
    models = {}
    for name, path in find_models(models_dir).items():
        models[name] = load_model(name, path, device)
        switch_path = Path(path).with_name("switch.json")
        if switch_path.exists():
            models[name + "+switch"] = with_switch(models[name], switch_path)
    return models


def make_batch(ids: np.ndarray, ts: np.ndarray, request_ts: int, device, max_len: int = MAX_LEN) -> dict:
    """One history as the evaluation builds it: the last max_len plays, left-padded, request time last."""
    ids, ts = ids[-max_len:], ts[-max_len:]
    x = np.zeros((1, max_len), dtype=np.int64)
    t = np.zeros((1, max_len + 1), dtype=np.int64)
    n = len(ids)
    if n:
        x[0, max_len - n:] = ids
        t[0, max_len - n:max_len] = ts
        t[0, :max_len - n] = ts[0]
    else:
        t[0, :max_len] = request_ts
    t[0, max_len] = request_ts
    return {"x": torch.as_tensor(x, device=device), "unix_ts": torch.as_tensor(t, device=device)}


@torch.no_grad()
def next_scores(lm: LoadedModel, history: pd.DataFrame, request_ts: int, repeat_weight: float = 1.0):
    """(scores over the model's ids, gate or None, number of history tracks the model knows).

    repeat_weight scales TempoRec's repeat bonus: 0 = no bonus (explore), 1 = the trained model,
    2 = twice the bonus (familiar)."""
    known = history[history["key"].isin(lm.to_internal.index)]
    ids = lm.to_internal.reindex(known["key"]).to_numpy(dtype=np.int64)
    device = next(lm.backbone.parameters()).device
    batch = make_batch(ids, known["unix_ts"].to_numpy(dtype=np.int64), int(request_ts), device, lm.max_len)
    scores, gate = score_next(lm.backbone, batch)
    if gate is not None and repeat_weight != 1.0:
        embs = lm.backbone.item_model.get_all_embeddings()
        state = lm.backbone.encode_sessions(batch, embs)[:, -1:, :]
        plain = lm.backbone.similarity_module(state, embs)[:, 0, :]
        scores = plain + repeat_weight * (scores - plain)
    scores = scores[0].float().clone()
    scores[: lm.n_skip] = float("-inf")
    if lm.switch is not None and len(ids):
        scores = apply_switch(lm, scores, ids, known["unix_ts"].to_numpy(dtype=np.int64), int(request_ts), repeat_weight)
    return scores, (None if gate is None else float(gate[0])), len(known)


def apply_switch(lm: LoadedModel, scores, ids: np.ndarray, ts: np.ndarray, request_ts: int, repeat_weight: float = 1.0):
    """TempoRec v2 for one listener, as src/repeat_switch.py scores it: z-scored model scores plus the
    window and full-history bonuses, each scaled by (2p - 1) of its switch (and by repeat_weight)."""
    sw = lm.switch
    replay = pd.Series(ids).duplicated().to_numpy()
    f = history_features(np.append(ids, 0), np.append(ts, request_ts), np.append(replay, False), 0, len(ids),
                         sw["max_len"])
    p_window, p_ever = (torch.as_tensor(p).reshape(1, 1) for p in switch_probs(sw, np.asarray([f], np.float32)))
    z = standardize(scores[None])
    in_window = torch.zeros_like(z, dtype=torch.bool)
    in_window[0, torch.as_tensor(ids[-sw["max_len"]:])] = True
    in_window[0, 0] = False
    u, inv = np.unique(ids, return_inverse=True)
    decayed = np.bincount(inv, weights=np.exp(-(request_ts - ts).astype(np.float64) / sw["tau_s"]), minlength=len(u))
    strength = torch.zeros_like(z)
    strength[0, torch.as_tensor(u)] = torch.as_tensor(np.log1p(decayed), dtype=torch.float32)
    out = switched_scores(z, in_window, strength, p_window, p_ever, repeat_weight * sw["l_win"],
                          repeat_weight * sw["l_hist"])
    return out[0]


def recommend(lm: LoadedModel, history: pd.DataFrame, request_ts: int, k: int = 10, repeat_weight: float = 1.0):
    """Top-k track keys for the next listen, the gate value and the number of known history tracks."""
    scores, gate, n_known = next_scores(lm, history, request_ts, repeat_weight)
    return list(lm.external[scores.topk(k).indices.cpu().numpy()]), gate, n_known


def rank_of(lm: LoadedModel, history: pd.DataFrame, request_ts: int, target_key: str, repeat_weight: float = 1.0):
    """Rank of target_key among all tracks for the next listen (1 = best), or None if the model doesn't know it."""
    if target_key not in lm.to_internal.index:
        return None
    scores, _, _ = next_scores(lm, history, request_ts, repeat_weight)
    return int((scores > scores[int(lm.to_internal[target_key])]).sum()) + 1


@torch.no_grad()
def closest_history_track(lm: LoadedModel, rec_key: str, history_keys: list):
    """The past track most similar to a recommendation (cosine of item embeddings): 'because you played'."""
    hist = [h for h in dict.fromkeys(history_keys) if h in lm.to_internal.index and h != rec_key]
    if not hist or rec_key not in lm.to_internal.index:
        return None
    embs = torch.nn.functional.normalize(lm.backbone.item_model.get_all_embeddings(), dim=-1)
    r = embs[int(lm.to_internal[rec_key])]
    h = embs[torch.as_tensor(lm.to_internal.reindex(hist).to_numpy(dtype=np.int64), device=embs.device)]
    return hist[int((h @ r).argmax())]


def recently_played(history: pd.DataFrame, k: int = 10) -> list:
    keys = history.loc[history["in_catalog"], "key"].tolist()
    return list(dict.fromkeys(reversed(keys)))[:k]


def recently_played_rank(history: pd.DataFrame, target_key: str, k: int = 10):
    """Rank of target_key in the k most recent distinct tracks, or None (recently played shows only those)."""
    order = recently_played(history, k)
    return order.index(target_key) + 1 if target_key in order else None


def hit_check(models: dict, history: pd.DataFrame, n: int, repeat_weight: float = 1.0) -> pd.DataFrame:
    """Hide each of the last n catalog plays in turn and rank it from the plays before it, at its own time.

    One row per hidden play: the track, whether it was a replay, and each method's rank (None = unknown)."""
    matched = np.flatnonzero(history["in_catalog"].to_numpy())
    rows = []
    for idx in matched[-n:]:
        before, target = history.iloc[:idx], history.iloc[idx]
        row = {"track": target["key"], "replay": target["key"] in set(before.loc[before["in_catalog"], "key"])}
        for name, lm in models.items():
            row[name] = rank_of(lm, before, int(target["unix_ts"]), target["key"],
                                repeat_weight if lm.tunable else 1.0)
        row["recently played"] = recently_played_rank(before, target["key"])
        rows.append(row)
    return pd.DataFrame(rows)


def find_models(models_dir) -> dict:
    """Every <models_dir>/<name>/best.ckpt, by name."""
    return {p.parent.name: str(p) for p in sorted(Path(models_dir).glob("*/best.ckpt"))}


def utc_request_time(hour: int = None, weekday: int = None) -> int:
    """Now in UTC, or today's date moved to the given hour (0-23) and weekday (Monday = 0)."""
    now = pd.Timestamp.now(tz="UTC")
    if hour is None:
        return int(now.timestamp())
    day = now.normalize() + pd.Timedelta(days=(weekday - now.weekday()) if weekday is not None else 0)
    return int((day + pd.Timedelta(hours=hour)).timestamp())
