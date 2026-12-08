"""Tests of the explorations on top of G2 + move probabilities (run.py --exp)."""

import math

import numpy as np
import pytest
import torch
from torch_geometric.loader import DataLoader

from tactigraph.graphs import make_dummy_graph
from tactigraph.model import (
    MOVE_EDGE,
    SUMMARY_PER_LEVEL,
    SUMMARY_SHARED,
    TactiGraphGNN,
    maia_summary_features,
)


def _move_table(graphs: list, levels: int = 3, seed: int = 0) -> dict:
    """A move table of random log-probabilities (<= 0) for the dummy graphs' move edges."""
    generator = torch.Generator().manual_seed(seed)
    counts = [int(g[MOVE_EDGE].edge_index.size(1)) for g in graphs]
    offsets = torch.zeros(len(counts) + 1, dtype=torch.long)
    offsets[1:] = torch.tensor(counts).cumsum(0)
    log_probs = -torch.rand(sum(counts), levels, generator=generator) * 4
    return {"log_probs": log_probs, "offsets": offsets, "puzzle_ids": [g.puzzle_id for g in graphs]}


def _batch(n: int = 5, levels: int = 3):
    """One batch of ``n`` dummy G2 graphs with random move probabilities, and the graphs themselves."""
    from tactigraph.hybrid import WithMoveProbabilities

    graphs = [make_dummy_graph("g2", seed=i) for i in range(n)]
    return next(iter(DataLoader(WithMoveProbabilities(graphs, _move_table(graphs, levels)), batch_size=n))), graphs


def test_policy_statistics_by_hand():
    """Three legal moves with probabilities 0.5, 0.3, 0.2 (one illegal): entropy, margin and rank of each."""
    from tactigraph.hybrid import MARGIN_CAP, policy_statistics

    probs = torch.tensor([[0.5, 0.3, 0.2, 0.0]] * 3)
    mask = probs > 0
    log_probs = torch.where(mask, probs.clamp_min(1e-30).log(), torch.full_like(probs, float("-inf")))
    stats = policy_statistics(log_probs, mask, torch.tensor([0, 1, 2]))
    entropy = -(0.5 * math.log(0.5) + 0.3 * math.log(0.3) + 0.2 * math.log(0.2))
    assert stats[:, 0].tolist() == pytest.approx([entropy] * 3, abs=1e-5)
    assert stats[:, 1].tolist() == pytest.approx(
        [math.log(0.5 / 0.3), math.log(0.3 / 0.5), math.log(0.2 / 0.5)], abs=1e-5
    )
    assert stats[:, 2].tolist() == pytest.approx([0.0, math.log(2), math.log(3)], abs=1e-6)
    # a lone legal move: no rival, so the margin is capped and the entropy is 0
    lone = torch.tensor([[0.0, float("-inf")]])
    single = policy_statistics(lone, torch.tensor([[True, False]]), torch.tensor([0]))
    assert single[0].tolist() == pytest.approx([0.0, MARGIN_CAP, 0.0])


def test_move_log_probabilities_with_policy_columns():
    """With policy=True the table gets, after the log-probabilities, three statistics per level and the log of
    the legal-move count; the log-probability columns are unchanged."""
    from tactigraph.hybrid import MOVE_INDEX, move_log_probabilities

    class FakeBackbone(torch.nn.Module):
        """A stand-in for Maia-2 whose favourite move depends on the skill input."""

        def __init__(self):
            """Create the one trainable weight."""
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(()))  # a trainable weight, like Maia-2's

        def forward(self, x, skill, _):
            """Move logits that are zero except move 1's, which is the skill category; no other outputs."""
            logits = torch.zeros(len(x), len(MOVE_INDEX))
            logits[:, 1] = skill.float()  # the favourite depends on the skill input
            return logits * self.scale, None, None

    boards = np.zeros((2, 18, 8, 8), dtype=np.uint8)
    move_index, legal = np.array([0, 1]), [[0, 1, 2], [0, 1]]
    plain = move_log_probabilities(FakeBackbone(), boards, move_index, legal, "cpu", levels=(1100, 1900))
    wide = move_log_probabilities(FakeBackbone(), boards, move_index, legal, "cpu", levels=(1100, 1900), policy=True)
    assert plain.shape == (2, 2) and wide.shape == (2, 2 * 4 + 1)
    assert torch.allclose(wide[:, :2], plain)
    assert wide[:, -1].tolist() == pytest.approx([math.log(3), math.log(2)])
    assert torch.isfinite(wide[:, 2:8]).all()  # no NaN or inf
    # no autograd graph is kept: Maia-2's activations must be freed batch by batch (a lost @torch.no_grad()
    # once ran out of GPU memory)
    assert not plain.requires_grad and not wide.requires_grad


def test_summary_features_match_a_hand_count():
    """Per graph: solver surprise sum/mean/max, opponent mean surprise, alternatives' max/total probability, the
    temptation gap, and the counts, recomputed edge by edge for every graph of the batch."""
    batch, graphs = _batch()
    features = maia_summary_features(batch, 3)
    assert features.shape == (len(graphs), 3 * SUMMARY_PER_LEVEL + SUMMARY_SHARED)
    offset = 0
    for g, graph in enumerate(graphs):
        k = graph[MOVE_EDGE].edge_index.size(1)
        kind = graph[MOVE_EDGE].edge_attr[:, :4].argmax(1)
        log_p = batch[MOVE_EDGE].maia[offset : offset + k]
        offset += k
        for level in range(3):
            s, p = -log_p[:, level], log_p[:, level].exp()
            sol, opp, alt = s[kind == 0], s[kind == 1], p[kind == 2]
            expected = [
                sol.sum() if len(sol) else 0.0,
                sol.mean() if len(sol) else 0.0,
                sol.max() if len(sol) else 0.0,
                opp.mean() if len(opp) else 0.0,
                alt.max() if len(alt) else 0.0,
                alt.sum() if len(alt) else 0.0,
                (alt.max() if len(alt) else 0.0) - (torch.exp(-sol.max()) if len(sol) else 1.0),
            ]
            got = [float(features[g, i * 3 + level]) for i in range(SUMMARY_PER_LEVEL)]
            assert got == pytest.approx([float(v) for v in expected], abs=1e-5), (g, level)
        assert float(features[g, -2]) == pytest.approx(math.log1p(int((kind == 0).sum())))
        assert float(features[g, -1]) == pytest.approx(math.log1p(int((kind == 2).sum())))


def test_summary_head_starts_at_zero_and_learns():
    """The summary head's output starts at exactly zero (the model predicts as without it), it gets gradients,
    and it is refused without move probabilities."""
    batch, _ = _batch(6)
    torch.manual_seed(0)
    model = TactiGraphGNN(hidden=32, num_layers=2, heads=4, dropout=0.0, move_maia_levels=3,
                          move_maia_stats=(torch.zeros(3), torch.ones(3)), maia_summary_levels=3)
    model.train()
    out = model(batch)
    out.sum().backward()
    assert model.summary[-1].weight.grad is not None and model.summary[-1].weight.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        with_head = model(batch)
        head, model.summary = model.summary, None
        without = model(batch)
        model.summary = head
    assert torch.allclose(with_head, without)
    with pytest.raises(ValueError):
        TactiGraphGNN(hidden=16, num_layers=1, heads=2, maia_summary_levels=3)


def test_exp_option_names_runs_and_needs_move_maia():
    """--exp adds -x<name> after -maiamoves, keeps every other part of the name, and needs --move-maia."""
    import run

    base = ["--model", "gnn", "--graph", "g2", "--arch", "aggrmax", "--ema", "--move-maia", "--train-size", "30000"]
    assert run.get_run_name(run.parse_args(base + ["--exp", "summary"])) == "g2-maiamoves-xsummary-aggrmax-ema-n30k_seed0"
    assert run.get_run_name(run.parse_args(base)) == "g2-maiamoves-aggrmax-ema-n30k_seed0"
    with pytest.raises(SystemExit):
        run.parse_args(["--model", "gnn", "--graph", "g2", "--exp", "summary"])
    assert set(run.EXPERIMENTS) >= {"lr3e-4", "summary", "policy", "elo2300"}


def test_move_table_cache_keeps_policy_and_levels_apart(tmp_path, monkeypatch):
    """The policy flag reaches the builder, the policy table gets its own cache folder, and a cached table of the
    wrong width is refused (a policy run can never silently read the plain table)."""
    import pandas as pd

    import tactigraph.hybrid as hybrid

    calls = []

    def fake_build(rows, variant, branch_policy, processes, levels, policy=False):
        """Stand-in for ``build_move_probabilities``: record the policy flag, return zeros of the right width."""
        calls.append(policy)
        width = len(levels) * 4 + 1 if policy else len(levels)
        return {"log_probs": torch.zeros(3, width), "offsets": torch.tensor([0, 3]), "puzzle_ids": ["a"]}

    monkeypatch.setattr(hybrid, "build_move_probabilities", fake_build)
    rows = pd.DataFrame({"PuzzleId": ["a"]})
    plain = hybrid.load_or_build_move_probabilities(rows, "train", "g2", cache_dir=tmp_path)
    wide = hybrid.load_or_build_move_probabilities(rows, "train", "g2", cache_dir=tmp_path, policy=True)
    assert calls == [False, True] and plain["log_probs"].size(1) == 3 and wide["log_probs"].size(1) == 13
    folders = sorted(p.name for p in tmp_path.iterdir())
    assert len(folders) == 2 and folders[1].endswith("_policy")
    # cached on the second call
    assert hybrid.load_or_build_move_probabilities(rows, "train", "g2", cache_dir=tmp_path, policy=True)["log_probs"].size(1) == 13
    assert calls == [False, True]
    torch.save({**plain, "log_probs": torch.zeros(3, 5)}, next((tmp_path / folders[0]).glob("*.pt")))
    with pytest.raises(RuntimeError, match="columns"):
        hybrid.load_or_build_move_probabilities(rows, "train", "g2", cache_dir=tmp_path)


def test_summary_head_trains_on_a_single_graph():
    """A last training batch of one graph does not break the summary head's BatchNorm."""
    batch, _ = _batch(1)
    model = TactiGraphGNN(hidden=32, num_layers=1, heads=4, move_maia_levels=3,
                          move_maia_stats=(torch.zeros(3), torch.ones(3)), maia_summary_levels=3).train()
    out = model(batch)
    assert out.shape == (1,) and model.summary[0].training
