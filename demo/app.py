"""Live demo: what will a listener play next?

    LASTFM_API_KEY=<your key> streamlit run demo/app.py

Models: demo/checkpoints/hstu/best.ckpt (copy an HSTU run's
logs/lightning/<run>/version_*/checkpoints/best.ckpt there) and, next to it, switch.json from
results/repeat_switch/hstu_s<same seed>/ for TempoRec v2, HSTU re-ranked by the learned switch.
Data: data/processed_v2/lastfm, or the folder in LASTFM_DATA.
"""
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

import demo_core as dc

ROOT = Path(__file__).resolve().parents[1]
DATA = os.environ.get("LASTFM_DATA", str(ROOT / "data/processed_v2/lastfm"))
CHECKPOINTS = Path(__file__).resolve().parent / "checkpoints"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
# The dataset listener the app opens on, and which of their test listens it predicts: the real next
# track (wig 12, odd nosdam) was played 160 times but not in the last 200 plays, so HSTU ranks it
# 100th and TempoRec v2 3rd. Other listeners are predicted at their 50th test listen.
DEMO_LISTENER, DEMO_LISTEN, DEFAULT_LISTEN = "user_000117", 9, 50

st.set_page_config(page_title="TempoRec demo", layout="wide")


@st.cache_resource(show_spinner="Loading the Last.fm 1K catalog...")
def get_catalog():
    return dc.load_catalog(DATA)


@st.cache_resource(show_spinner="Loading models (about 2 minutes on the first launch)...")
def get_models():
    return dc.load_models(CHECKPOINTS)


@st.cache_data(show_spinner=False)
def dataset_users():
    return sorted(pd.read_parquet(f"{DATA}/test.parquet", columns=["user_id"])["user_id"].unique())


@st.cache_data(show_spinner="Loading this listener's history...")
def dataset_history(user):
    """All of one listener's listens (train, validation, test) in time order, with a test flag."""
    parts = [pd.read_parquet(f"{DATA}/{split}.parquet", columns=["user_id", "item_id", "datetime"],
                             filters=[("user_id", "==", user)]).assign(test=split == "test")
             for split in ("train", "val", "test")]
    return pd.concat(parts).sort_values("datetime", kind="stable").reset_index(drop=True)


@st.cache_data(show_spinner="Fetching recent scrobbles from Last.fm...", ttl=120)
def lastfm_history(username, api_key):
    return dc.fetch_recent_tracks(username, api_key)


def display_name(name):
    return "TempoRec v2" if name.endswith("+switch") else ("HSTU" if "hstu" in name else name)


def fmt_rank(r):
    return "–" if r is None or pd.isna(r) else (f"{int(r)} ✓" if r <= 10 else f"{int(r):,}")


def show_hit_check(table):
    """Per hidden play: the track, replay or new, and each method's rank of it; then hits in the top 10."""
    shown = pd.DataFrame({"hidden play": [f"{catalog.title(k)} · {catalog.artist.get(k, '')}" for k in table["track"]],
                          "kind": ["replay" if r else "new" for r in table["replay"]]})
    summary = []
    for col in table.columns[2:]:
        label = display_name(col) if col in models else "Recently played"
        shown[label] = [fmt_rank(r) for r in table[col]]
        hits = int((table[col].fillna(10**9) <= 10).sum())
        summary.append(f"**{label}** {hits} of {len(table)}")
    st.dataframe(shown, hide_index=True, width="stretch")
    st.write("In the top 10: " + " · ".join(summary) + ". A ✓ marks a hit; – means the track isn't in that "
             "method's catalog or list.")


catalog = get_catalog()
models = get_models()

st.title("TempoRec: what will you play next?")
st.caption("Non-commercial research demo for DATA/MSML 612. Music data: Last.fm 1K (Celma, 2010), distributed "
           "with permission of Last.fm; live listening history from the [Last.fm](https://www.last.fm) API. "
           "Usernames and scrobbles are fetched live and never stored.")
if not models:
    st.error("No models found. Copy each run's best.ckpt to demo/checkpoints/<name>/best.ckpt.")
    st.stop()

with st.sidebar:
    st.header("Listener")
    mode = st.radio("Whose listening history?", ["Last.fm 1K listener (dataset)", "Last.fm username",
                                                 "New listener: pick artists"], key="mode")
    st.header("Time of the request")
    use_now = st.toggle("Now (UTC)", value=True, key="use_now")
    hour = st.slider("Hour of day (UTC)", 0, 23, 20, disabled=use_now, key="hour")
    weekday = st.selectbox("Day of week", WEEKDAYS, index=4, disabled=use_now, key="weekday")
    st.header("TempoRec v2")
    repeat_weight = st.slider("Familiar ← → new", 0.0, 2.0, 1.0, 0.25, key="repeat_weight",
                              help="Scales TempoRec v2's repeat bonuses: 0 = none (plain HSTU), "
                                   "1 = as fitted, 2 = twice the bonus.")
    repeat_weight = 2.0 - repeat_weight  # slider runs from familiar (left) to new (right)

request_ts = dc.utc_request_time() if use_now else dc.utc_request_time(hour, WEEKDAYS.index(weekday))

history, actual = None, None
if mode == "Last.fm username":
    c1, c2 = st.columns([2, 2])
    username = c1.text_input("Last.fm username", key="username", placeholder="e.g. rj")
    api_key = os.environ.get("LASTFM_API_KEY") or c2.text_input(
        "Last.fm API key", type="password", key="api_key", help="Free from last.fm/api/account/create; not stored.")
    if username and api_key:
        try:
            scrobbles = dc.match_to_catalog(lastfm_history(username.strip(), api_key.strip()), catalog)
        except dc.LastfmError as e:
            st.error(str(e))
            st.stop()
        n, hits = len(scrobbles), int(scrobbles["in_catalog"].sum())
        st.write(f"**{hits} of {n}** recent scrobbles are in the catalog "
                 f"({hits / max(n, 1):.0%}). The catalog stops in 2009, so newer music can't match.")
        if hits < 5:
            st.info("Too few of these plays are in the catalog to personalise. Switch to "
                    "\"New listener: pick artists\" in the sidebar.")
            st.stop()
        history = scrobbles
        if st.toggle("Check against my real plays", key="check",
                     help="Hides each of your latest catalog plays in turn, recommends from the plays before it at "
                          "its own time, and shows where each method ranked the track you actually played."):
            n_check = st.slider("How many of your latest catalog plays to test", 1, min(10, hits - 1),
                                min(5, hits - 1), key="n_check")
            with st.spinner("Ranking your real plays..."):
                check_table = dc.hit_check(models, scrobbles, n_check, repeat_weight=repeat_weight)
            st.subheader("Check against your real plays")
            show_hit_check(check_table)
elif mode == "New listener: pick artists":
    options = list(catalog.artist_plays.index[:2000])
    artists = st.multiselect("Pick 3 to 5 artists you like", options, max_selections=5, key="artists",
                             default=options[:3])
    if artists:
        history = dc.history_from_artists(artists, catalog, request_ts)
else:
    users = dataset_users()
    user = st.selectbox("Listener from Last.fm 1K (test period, 2009)", users, key="dataset_user",
                        index=users.index(DEMO_LISTENER) if DEMO_LISTENER in users else 0)
    full = dataset_history(user)
    test_pos = full.index[full["test"]].to_numpy()
    if len(test_pos) < 2:
        st.info("This listener has too few test listens; pick another.")
        st.stop()
    position = DEMO_LISTEN if user == DEMO_LISTENER else min(DEFAULT_LISTEN, len(test_pos) - 1)
    target = test_pos[position]
    h = full.iloc[:target]  # every earlier listen, as in the evaluation; models read the last 200
    history = pd.DataFrame({"key": h["item_id"].values, "unix_ts": (h["datetime"].astype("int64") // 10**9).values,
                            "in_catalog": True})
    nxt = actual = full.iloc[target]["item_id"]
    st.success(f"Actual next track (from the data): **{catalog.title(nxt)}** · {catalog.artist.get(nxt, '')}")
    if use_now:  # for a dataset listener, "now" is the moment of that listen
        request_ts = int(full.iloc[target]["datetime"].value // 10**9)
    ranks = [f"**{display_name(n)}** {fmt_rank(dc.rank_of(lm, history, request_ts, nxt, repeat_weight))}"
             for n, lm in models.items()]
    ranks.append(f"**Recently played** {fmt_rank(dc.recently_played_rank(history, nxt))}")
    st.write("Rank of the actual next track: " + " · ".join(ranks))

if history is None or history.empty:
    st.info("Enter a username or pick artists to get recommendations.")
    st.stop()

when = datetime.fromtimestamp(request_ts, tz=timezone.utc)
st.caption(f"Recommending for {when:%A %H:%M} UTC.")

played = set(history.loc[history["in_catalog"], "key"])
left, right = st.columns([1, 3])
with left:
    st.subheader("Recent listening")
    recent = history[history["in_catalog"]].tail(10).iloc[::-1]
    st.dataframe(pd.DataFrame({"track": [catalog.title(k) for k in recent["key"]],
                               "artist": [catalog.artist.get(k, "") for k in recent["key"]]}),
                 hide_index=True, width="stretch")

with right:
    columns = st.columns(len(models) + 1)
    for col, (name, lm) in zip(columns, models.items()):
        recs, n_known = dc.recommend(lm, history, request_ts, repeat_weight=repeat_weight)
        with col:
            st.subheader(display_name(name))
            caption = f"{n_known} history tracks known to this model"
            if lm.switch is not None:
                caption += " · HSTU re-ranked by a repeat-or-explore switch over the whole history"
            st.caption(caption)
            for i, key in enumerate(recs, 1):
                tag = "replay" if key in played else "new"
                hit = " ✅ **actual next**" if key == actual else ""
                st.markdown(f"{i}. **{catalog.title(key)}** · {catalog.artist.get(key, '')} `{tag}`{hit}")
            with st.expander("Why these?"):
                for key in recs[:5]:
                    because = dc.closest_history_track(lm, key, list(played))
                    if because:
                        st.write(f"{catalog.title(key)}: closest to your **{catalog.title(because)}**")
    with columns[-1]:
        st.subheader("Recently played")
        st.caption("Baseline: your 10 most recent different tracks")
        for i, key in enumerate(dc.recently_played(history), 1):
            hit = " ✅ **actual next**" if key == actual else ""
            st.markdown(f"{i}. **{catalog.title(key)}** · {catalog.artist.get(key, '')} `replay`{hit}")
