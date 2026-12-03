import numpy as np
import pytest
import torch

from next_track import catalog_ids
from repeat_switch import DAY, full_history_strength
from switch_net import SwitchNet, fix_bonus, history_topk, standardize
from test_next_track import toy_seq


def test_running_history_sums_match_the_direct_sums():
    # several targets per listener, so the running sums are decayed and extended between targets
    seq, targets, taus = toy_seq(), np.array([3, 4, 5, 6, 9, 10]), [0.5 * DAY, DAY, 30 * DAY]
    ids, vals = history_topk(seq, targets, catalog_ids(5), taus, top_k=6)
    direct, _ = full_history_strength(seq, targets, catalog_ids(5), 6, taus)
    for r in range(len(targets)):
        for j, tau in enumerate(taus):
            dense = torch.zeros(6)
            dense[torch.as_tensor(ids[r])] = torch.as_tensor(vals[r, :, j])
            dense[0] = 0  # empty slots point at id 0
            assert dense.tolist() == pytest.approx(direct[tau][r].tolist(), abs=1e-6)


def test_top_k_keeps_the_most_played_tracks():
    # listener 0 before position 6 (hour 6): track 0 at hours 0 and 2, track 1 at hours 1 and 5, tracks 2
    # and 3 once -> track 1 (id 2) has the largest decayed sum
    ids, vals = history_topk(toy_seq(), np.array([6]), catalog_ids(5), [DAY], top_k=1)
    assert ids.tolist() == [[2]] and vals[0, 0, 0] > np.log(2)


def test_switch_net_adds_switched_bonuses():
    net = SwitchNet(n_state=2, n_features=1, n_taus=2, hidden=4, init_tau=0)
    with torch.no_grad():
        net.mlp[2].bias.fill_(20.0)  # both switches on (p = 1)
        net.mlp[2].weight.zero_()
    z = torch.zeros(1, 4)
    in_window = torch.tensor([[False, True, False, False]])
    hist_cols = torch.tensor([[2, -1]])  # column 2 has history; the second slot is empty
    hist_vals = torch.tensor([[[1.0, 3.0], [9.0, 9.0]]])
    out, logits = net(torch.zeros(1, 2), torch.zeros(1, 1), z, in_window, hist_cols, hist_vals)
    assert logits.shape == (1, 2)
    assert out[0].tolist() == pytest.approx([0.0, 1.0, 0.5, 0.0])  # w_window 1; w_hist [0.5, 0] . [1, 3]


def test_switch_net_learns_to_boost_a_replayed_track():
    torch.manual_seed(0)
    net = SwitchNet(n_state=2, n_features=1, n_taus=1, hidden=4, init_tau=0)
    opt = torch.optim.Adam(net.parameters(), lr=0.05)
    z = torch.zeros(8, 5)
    hist_cols = torch.full((8, 1), 3)
    true = torch.full((8,), 3)  # the next track is always the one with history
    for _ in range(50):
        out, _ = net(torch.zeros(8, 2), torch.zeros(8, 1), z, torch.zeros(8, 5, dtype=torch.bool), hist_cols,
                     torch.ones(8, 1, 1))
        loss = torch.nn.functional.cross_entropy(out, true)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert out[0].argmax().item() == 3


def test_standardize():
    z = standardize(torch.tensor([[1.0, 3.0]]))
    assert z.tolist() == [[-1.0, 1.0]]


def test_fix_bonus_sets_and_freezes_the_chosen_weights():
    net = SwitchNet(n_state=2, n_features=1, n_taus=3, hidden=4)
    fix_bonus(net, {"l_win": 2.0, "l_hist": 0.25, "tau_s": 365 * 86400})
    assert net.w_window.item() == 2.0 and not net.w_window.requires_grad
    assert net.w_hist.tolist() == [0.0, 0.0, 0.25] and not net.w_hist.requires_grad
