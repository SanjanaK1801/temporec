import sys
from pathlib import Path

import plot_results

FIGURES = ["lastfm_models.png", "lastfm_seeds.png", "temporec_v2_gains.png", "movielens.png", "switch_net_epochs.png"]


def test_draws_every_figure_from_the_committed_results(tmp_path, monkeypatch):
    results = Path(__file__).resolve().parents[1] / "results"
    monkeypatch.setattr(sys, "argv", ["plot_results.py", "--results", str(results), "--out", str(tmp_path)])
    plot_results.main()
    assert all((tmp_path / name).stat().st_size > 0 for name in FIGURES)


def test_lastfm_rows_are_weakest_first_and_end_with_temporec_v2():
    rows = plot_results.lastfm_rows(Path(__file__).resolve().parents[1] / "results")
    assert rows[0][0] == "Most popular" and rows[-1][0] == "TempoRec v2"
    assert abs(rows[-1][1] - 0.2318) < 5e-5
