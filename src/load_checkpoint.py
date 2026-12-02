"""Load a trained HSTU, SASRec or TempoRec model from the best.ckpt that training wrote (TR-11).

The training scripts save Lightning checkpoints under logs/lightning/<run>/version_*/checkpoints/.
RecTools can rebuild the whole model from one (weights, settings and item ids), with two catches:

- The checkpoint names the trainer builder used in training (make_trainer_func returns a nested
  function), which can't be pickled back, so it is replaced with RecTools' default trainer.
- RecTools restores through a short fit with no training batches, so nothing is trained, but
  Lightning refuses to restore an epoch past the trainer's epoch cap (3 by default). The cap is set
  from the checkpoint instead.

TempoRec checkpoints need src/ on the import path (they name temporec.TempoRecBackbone).
"""
import torch
from rectools.models import HSTUModel


def load_checkpoint(path, device: str = "cpu"):
    """The fitted RecTools model saved in `path`, in eval mode on `device`."""
    epoch = torch.load(path, map_location="cpu", weights_only=False).get("epoch", 0)
    model = HSTUModel.load_from_checkpoint(path, model_params_update={"get_trainer_func": None, "epochs": epoch + 1},
                                           map_location=device)
    model.lightning_model.torch_model.to(device).eval()
    return model
