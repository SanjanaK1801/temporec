import numpy as np
import torch
from rectools.dataset import Dataset

from load_checkpoint import load_checkpoint
from models import build_model, make_trainer_func
from temporec import score_next
from test_temporec import listens


def test_checkpoint_past_three_epochs_loads_with_the_same_scores(tmp_path):
    # RecTools' default trainer stops at 3 epochs and used to refuse a checkpoint from epoch 4
    trainer_func = make_trainer_func(str(tmp_path), "run", max_epochs=4, patience=10, accelerator="cpu",
                                     filter_viewed=False)
    model = build_model("hstu", trainer_func, time_embeddings=True, repeat_gate=True, gate_window=5, n_factors=8,
                        session_max_len=10, n_negatives=6, batch_size=16)
    model.fit(Dataset.construct(listens()))
    last = next(tmp_path.glob("run/version_*/checkpoints/last.ckpt"))
    assert torch.load(last, weights_only=False)["epoch"] == 3

    loaded = load_checkpoint(last)
    assert list(loaded.data_preparator.item_id_map.external_ids) == list(model.data_preparator.item_id_map.external_ids)
    batch = {"x": torch.tensor([[0, 0, 0, 0, 0, 3, 4, 3, 5, 6]]),
             "unix_ts": torch.arange(11).unsqueeze(0) * 600 + 1_200_000_000}
    model.lightning_model.torch_model.eval()
    with torch.no_grad():
        want, want_gate = score_next(model.lightning_model.torch_model, batch)
        got, got_gate = score_next(loaded.lightning_model.torch_model, batch)
    assert torch.allclose(want, got) and torch.allclose(want_gate, got_gate)
    assert np.isfinite(got.numpy()).any()
