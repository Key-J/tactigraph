"""Tests for ``tactigraph.model`` and ``tactigraph.train`` on random graphs.

These run on CPU in seconds and need no data. Run with ``uv run pytest``.
"""

import torch
from torch_geometric.loader import DataLoader

from tactigraph.graphs import make_dummy_graph
from tactigraph.model import GatedSumPool, TactiGraphGNN, count_parameters
from tactigraph.train import predict, set_seed, train_model

# These tiny models gain nothing from every CPU core, and an uncapped run next
# to a training job overloads the CPU, so the tests use a few threads.
torch.set_num_threads(4)


def test_forward_and_backward_on_every_variant():
    """One rating per graph; every used parameter gets a gradient (G2 batches have branches)."""
    for variant in ("g0", "g1", "g2"):
        batch = next(iter(DataLoader([make_dummy_graph(variant, seed=i) for i in range(6)], batch_size=6)))
        model = TactiGraphGNN(hidden=32, num_layers=2, heads=4, target_mean=1500, target_sd=400)
        out = model(batch)
        assert out.shape == (6,)
        out.sum().backward()
        missing = [name for name, p in model.named_parameters() if p.grad is None and "lin_skip" not in name]
        if variant != "g2":  # without branch positions the branch pool gets no gradient, by design
            missing = [name for name in missing if not name.startswith("branch_pool")]
        assert not missing, missing


def test_branch_vector_is_zero_without_branches():
    """Gated-sum pooling of an empty group gives a zero vector."""
    pool = GatedSumPool(8)
    pooled = pool(torch.randn(0, 8), torch.empty(0, dtype=torch.long), num_groups=3)
    assert torch.equal(pooled, torch.zeros(3, 8))


def test_parameter_count_leaves_out_lin_skip():
    """count_parameters excludes TransformerConv's unused lin_skip weights."""
    model = TactiGraphGNN(hidden=32, num_layers=1, heads=4)
    skip = sum(p.numel() for name, p in model.named_parameters() if "lin_skip" in name)
    assert skip > 0
    assert count_parameters(model) == sum(p.numel() for p in model.parameters()) - skip


def test_training_loop_reduces_the_loss_and_keeps_the_best_epoch(tmp_path):
    """A few epochs on random graphs lower the validation error; predictions keep the dataset order."""
    set_seed(0)
    graphs = [make_dummy_graph("g1", seed=i) for i in range(64)]
    ratings = torch.cat([g.y for g in graphs])
    model = TactiGraphGNN(hidden=32, num_layers=2, heads=4, dropout=0.0, target_mean=float(ratings.mean()),
                          target_sd=float(ratings.std()))
    history = train_model(
        model,
        DataLoader(graphs, batch_size=16, shuffle=True),
        DataLoader(graphs, batch_size=32),
        target_sd=float(ratings.std()),
        max_epochs=30,
        patience=30,
        checkpoint_path=tmp_path / "best.pt",
        device="cpu",
    )
    assert history["val_rmse"].min() < history["val_rmse"].iloc[0]
    assert (tmp_path / "best.pt").exists()
    preds = predict(model, DataLoader(graphs, batch_size=32), device="cpu")
    assert list(preds["puzzle_id"]) == [g.puzzle_id for g in graphs]
    rmse = float(((torch.tensor(preds["y_pred"].to_numpy()) - ratings) ** 2).mean().sqrt())
    assert abs(rmse - history["val_rmse"].min()) < 1e-3  # the model holds the best epoch's weights


def test_default_model_is_unchanged_by_the_variant_options():
    """The proposal's model keeps its exact size: 2,201,601 parameters at width 128, 4 layers."""
    assert count_parameters(TactiGraphGNN(hidden=128, num_layers=4, heads=4)) == 2_201_601


def test_architecture_variants_run():
    """Mean/max aggregation over relations, GATv2 and jumping knowledge: one rating per graph, gradients flow."""
    batch = next(iter(DataLoader([make_dummy_graph("g1", seed=i) for i in range(4)], batch_size=4)))
    for options in (
        {"relation_aggr": "mean"},
        {"relation_aggr": "max"},
        {"conv": "gatv2"},
        {"jumping_knowledge": True},
    ):
        torch.manual_seed(0)
        model = TactiGraphGNN(hidden=32, num_layers=2, heads=4, target_mean=1500, target_sd=400, **options)
        out = model(batch)
        assert out.shape == (4,) and torch.isfinite(out).all(), options
        out.sum().backward()
        assert model.encoder.weight.grad is not None, options


def test_masked_feature_groups_cover_exactly_their_columns():
    """Hand-derived column ranges from the schema's order: type 0-5, side 6, file 7-14, rank 15-22,
    value 23, degree 24-29, mobility 30-32, time step 33, branch flag 34."""
    expected = {"degree": range(24, 30), "mobility": range(30, 33), "time_step": range(33, 34)}
    for name, columns in expected.items():
        mask = TactiGraphGNN(hidden=16, num_layers=1, heads=2, masked_features=(name,)).node_mask
        assert mask.shape == (35,)
        assert [i for i in range(35) if mask[i] == 0] == list(columns), name
    both = TactiGraphGNN(hidden=16, num_layers=1, heads=2, masked_features=("degree", "time_step")).node_mask
    assert [i for i in range(35) if both[i] == 0] == list(range(24, 30)) + [33]
    assert TactiGraphGNN(hidden=16, num_layers=1, heads=2).node_mask.eq(1).all()  # default: nothing masked


def test_masked_columns_cannot_change_the_prediction():
    """Any values in masked columns give the same ratings; changing a visible column changes them."""
    graphs = [make_dummy_graph("g2", seed=i) for i in range(4)]
    torch.manual_seed(0)
    model = TactiGraphGNN(hidden=32, num_layers=2, heads=4, dropout=0.0, masked_features=("degree",)).eval()
    batch = next(iter(DataLoader(graphs, batch_size=4)))
    before = model(batch)
    scrambled = batch.clone()
    scrambled["piece"].x[:, 24:30] = torch.randn_like(scrambled["piece"].x[:, 24:30]) * 50
    assert torch.allclose(model(scrambled), before)
    visible = batch.clone()
    visible["piece"].x[:, 30:33] += 5.0  # mobility: not masked here
    assert not torch.allclose(model(visible), before)


def test_mask_is_not_saved_so_old_checkpoints_still_load():
    """The mask is a non-persistent buffer: state dicts keep their keys in both directions."""
    plain = TactiGraphGNN(hidden=16, num_layers=1, heads=2)
    masked = TactiGraphGNN(hidden=16, num_layers=1, heads=2, masked_features=("mobility",))
    assert "node_mask" not in masked.state_dict()
    masked.load_state_dict(plain.state_dict())  # strict: raises if the keys differ
    assert masked.node_mask[30:33].eq(0).all()  # loading weights leaves the mask alone


def test_unknown_masked_feature_is_refused():
    """Only NODE_FEATURES groups can be masked."""
    try:
        TactiGraphGNN(hidden=16, num_layers=1, heads=2, masked_features=("degrees",))
    except ValueError as error:
        assert "degrees" in str(error)
    else:
        raise AssertionError("expected a ValueError")


def test_column_statistics_match_stacking_every_row(monkeypatch):
    """column_mean_std merges chunks and blocks into the mean and sample s.d. of all rows stacked."""
    import tactigraph.model as model_module
    from tactigraph.model import column_mean_std

    generator = torch.Generator().manual_seed(0)
    blocks = [torch.randint(-20, 30, (n, 4), generator=generator).half() for n in (1000, 1, 0, 2345)]
    for block in blocks:
        block[:, 3] = 7  # a constant column
    monkeypatch.setattr(model_module, "STATISTICS_CHUNK_ROWS", 333)  # several chunks per block
    mean, std = column_mean_std(blocks)
    stacked = torch.cat(blocks).double()
    expected_std = stacked.std(dim=0).float()
    expected_std[3] = 1.0  # constant columns are only centered
    assert torch.allclose(mean, stacked.mean(dim=0).float(), rtol=0, atol=1e-6)
    assert torch.allclose(std, expected_std, rtol=1e-6, atol=0)
    assert mean.dtype == std.dtype == torch.float32

    no_mean, no_std = column_mean_std([torch.zeros(0, 3)])  # no rows (e.g. a relation without edges)
    assert torch.equal(no_mean, torch.zeros(3)) and torch.equal(no_std, torch.ones(3))
    one_mean, one_std = column_mean_std([torch.tensor([[2.0, 5.0]])])  # one row: no spread
    assert torch.equal(one_mean, torch.tensor([2.0, 5.0])) and torch.equal(one_std, torch.ones(2))


def test_merged_relations_are_the_exact_union_with_their_types():
    """On Fig. 1's G1 graph: every relation's edges appear once, in EDGE_TYPES order, each with its
    relation's one-hot and its own features (zero-padded to 9)."""
    from test_graphs import FIG1

    from tactigraph.graphs import EDGE_TYPES, puzzle_to_graph
    from tactigraph.model import MERGED_EDGE_DIM, merge_relations

    graph = puzzle_to_graph(FIG1, "g1")
    index_dict = {et: graph[et].edge_index for et in EDGE_TYPES}
    attr_dict = {et: graph[et].edge_attr for et in EDGE_TYPES}
    index, attr = merge_relations(index_dict, attr_dict)
    assert MERGED_EDGE_DIM == 10 + 9
    assert index.size(1) == sum(index_dict[et].size(1) for et in EDGE_TYPES) == attr.size(0)
    start = 0
    for i, edge_type in enumerate(EDGE_TYPES):
        n, width = index_dict[edge_type].size(1), attr_dict[edge_type].size(1)
        block = slice(start, start + n)
        assert torch.equal(index[:, block], index_dict[edge_type]), edge_type
        assert torch.equal(attr[block, :10], torch.nn.functional.one_hot(torch.full((n,), i), 10).float()), edge_type
        assert torch.equal(attr[block, 10 : 10 + width], attr_dict[edge_type]), edge_type
        assert attr[block, 10 + width :].abs().sum() == 0, edge_type
        start += n
    assert any(index_dict[et].size(1) > 0 for et in EDGE_TYPES[:3])  # Fig. 1 has rule edges to merge


def test_homogeneous_variant_trains_with_fewer_parameters():
    """One attention over all relations: one rating per graph, gradients flow, far fewer parameters."""
    batch = next(iter(DataLoader([make_dummy_graph("g2", seed=i) for i in range(4)], batch_size=4)))
    torch.manual_seed(0)
    model = TactiGraphGNN(hidden=32, num_layers=2, heads=4, target_mean=1500, target_sd=400, conv="homogeneous")
    out = model(batch)
    assert out.shape == (4,) and torch.isfinite(out).all()
    out.sum().backward()
    assert model.layers[0].conv.lin_query.weight.grad is not None
    hetero = TactiGraphGNN(hidden=32, num_layers=2, heads=4)
    assert count_parameters(model) < count_parameters(hetero)
