import pytest
import torch

from gsplat.strategy import BudgetStrategy


def test_budget_schedule_uses_actual_refinement_events():
    strategy = BudgetStrategy(cap_max=100, refine_start_iter=500,
                              refine_stop_iter=1000, refine_every=100)
    assert strategy.target_count(20, 500) == 20
    assert strategy.target_count(20, 600) == 55
    assert strategy.target_count(20, 900) == 100
    assert strategy.target_count(20, 999) == 100


def test_paused_events_and_empty_schedule():
    strategy = BudgetStrategy(cap_max=100, refine_start_iter=0,
                              refine_stop_iter=600, refine_every=100,
                              reset_every=300, pause_refine_after_reset=200)
    assert strategy.target_count(20, 100) == 20
    assert strategy.target_count(20, 200) == 80
    assert strategy.target_count(20, 500) == 100
    strategy.refine_stop_iter = 100
    assert strategy.target_count(20, 200) == 20


def test_error_attribution_ignores_padding_and_counts_views():
    state = {k: torch.zeros(3) for k in ("error_mass", "edge_mass", "score_count")}
    ids = torch.tensor([[[[0, 1], [0, -1]]], [[[0, 2], [2, 1]]]])
    weights = torch.tensor([[[[0.8, 0.2], [0.5, 0.0]]], [[[0.5, 0.5], [0.4, 0.0]]]])
    errors = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]])
    BudgetStrategy._accumulate(state, ids, weights, errors)
    torch.testing.assert_close(state["error_mass"], torch.tensor([3.3, 0.2, 3.1]))
    torch.testing.assert_close(state["score_count"], torch.tensor([2.0, 1.0, 1.0]))


def make_params(n, device="cpu"):
    params = torch.nn.ParameterDict({
        "means": torch.zeros(n, 3, device=device),
        "scales": torch.full((n, 3), -6.0, device=device),
        "quats": torch.tensor([[1., 0., 0., 0.]], device=device).repeat(n, 1),
        "opacities": torch.zeros(n, device=device),
        "colors": torch.zeros(n, 3, device=device),
    })
    optimizers = {k: torch.optim.Adam([v]) for k, v in params.items()}
    return params, optimizers


def test_error_selects_useful_parent_and_keeps_optimizer_state():
    strategy = BudgetStrategy(cap_max=4, refine_start_iter=0, refine_stop_iter=2,
                              refine_every=1, gradient_weight=0, error_weight=1)
    params, optimizers = make_params(3)
    params["means"].data[:, 0] = torch.tensor([1., 2., 3.])
    sum(p.sum() for p in params.values()).backward()
    for opt in optimizers.values():
        opt.step()
        opt.zero_grad()
    expected = params["means"][1].detach().clone()
    state = strategy.initialize_state()
    strategy._ensure_state(params, state)
    state.update(grad2d=torch.ones(3), count=torch.ones(3))
    state["error_mass"][:] = torch.tensor([1., 10., 2.])
    state["score_count"].fill_(5)
    assert strategy._grow_gs(params, optimizers, state, 1) == (1, 0)
    torch.testing.assert_close(params["means"][-1], expected)
    assert len(params["means"]) == 4
    for k, opt in optimizers.items():
        assert opt.param_groups[0]["params"][0] is params[k]
        assert opt.state[params[k]]["exp_avg"].shape == params[k].shape
    assert not state["error_mass"].any()
    assert not state["score_count"].any()
    assert strategy._grow_gs(params, optimizers, state, 1) == (0, 0)


def test_rejects_initial_count_over_budget_and_invalid_settings():
    params, _ = make_params(3)
    strategy = BudgetStrategy(cap_max=2)
    with pytest.raises(ValueError, match="Initial count"):
        strategy._ensure_state(params, strategy.initialize_state())
    with pytest.raises(ValueError):
        BudgetStrategy(score_every=0)
    with pytest.raises(ValueError):
        BudgetStrategy(error_weight=float("nan"))


@pytest.mark.parametrize("mode,policy,expected", [
    ("random", "clone", (1, 1)), ("long_axis", "clone", (1, 1)),
    ("random", "split", (0, 2)), ("long_axis", "split", (0, 2)),
    ("random", "method_default", (1, 1)),
    ("long_axis", "method_default", (0, 2)),
])
def test_clone_policy_is_independent_of_split_operator(mode, policy, expected):
    strategy = BudgetStrategy(cap_max=4, refine_start_iter=0, refine_stop_iter=2,
        refine_every=1, error_weight=0, split_mode=mode, clone_policy=policy)
    params, opts = make_params(2)
    params['scales'].data[1].fill_(-2)
    sum(p.square().sum() for p in params.values()).backward()
    for opt in opts.values():
        opt.step()
        opt.zero_grad()
    state = strategy.initialize_state()
    strategy._ensure_state(params, state)
    state.update(grad2d=torch.ones(2), count=torch.ones(2))
    assert strategy._grow_gs(params, opts, state, 1) == expected
    assert len(params['means']) == 4


def test_independent_sampler_ignores_structural_random_draws():
    def sequence(draws):
        generator = torch.Generator().manual_seed(104771)
        loader = torch.utils.data.DataLoader(list(range(23)), batch_size=1,
                                            shuffle=True, generator=generator)
        result = []
        for _ in range(3):
            for item in loader:
                result.extend(item.tolist())
                torch.randn(draws)
        return result
    assert sequence(0) == sequence(1000)


def test_split_adds_one_net_gaussian_and_can_underfill():
    strategy = BudgetStrategy(cap_max=7, refine_start_iter=0, refine_stop_iter=2,
                              refine_every=1, error_weight=0)
    params, optimizers = make_params(3)
    params["scales"].data.fill_(-2)
    state = strategy.initialize_state()
    strategy._ensure_state(params, state)
    state.update(grad2d=torch.tensor([1., 2., 0.]), count=torch.ones(3))
    # Optimizer state is created by a real step before structural updates.
    sum(p.sum() for p in params.values()).backward()
    for opt in optimizers.values():
        opt.step()
        opt.zero_grad()
    assert strategy._grow_gs(params, optimizers, state, 1) == (0, 2)
    assert len(params["means"]) == 5  # Only two parents qualify; do not force 7.
    strategy._prune_gs(params, optimizers, state, 1)
    assert state["growth_history"][-1]["after"] == 5
    for key in ("grad2d", "count", "error_mass", "edge_mass", "score_count"):
        assert state[key].shape == (5,)


def test_uncapped_long_axis_growth_splits_every_eligible_parent():
    strategy = BudgetStrategy(cap_max=None, split_mode="long_axis")
    params, optimizers = make_params(4)
    sum(p.sum() for p in params.values()).backward()
    for optimizer in optimizers.values():
        optimizer.step()
        optimizer.zero_grad()
    params["opacities"].data[-1] = -10
    state = strategy.initialize_state()
    strategy._ensure_state(params, state)
    state.update(grad2d=torch.tensor([1., 2., 0., 3.]), count=torch.ones(4))
    assert strategy._grow_gs(params, optimizers, state, 600) == (0, 2)
    assert strategy._prune_gs(params, optimizers, state, 600) == 1
    event = state["growth_history"][0]
    assert event["target"] is None
    assert event["eligible"] == event["added"] == 2
    assert event["after"] == 5


@pytest.mark.parametrize("rank,extra_parent", [("gradient", 1), ("residual", 2)])
def test_fallback_uses_vacant_slots_after_ordinary_growth(rank, extra_parent):
    strategy = BudgetStrategy(
        cap_max=7, refine_start_iter=0, refine_stop_iter=2, refine_every=1,
        split_mode="long_axis", fallback_rank=rank, fallback_start_iter=1,
        fallback_max=1,
    )
    params, optimizers = make_params(5)
    params["means"].data[:, 1] = torch.arange(5)
    params["opacities"].data[4] = -10
    state = strategy.initialize_state()
    strategy._ensure_state(params, state)
    state.update(
        grad2d=torch.tensor([0.0003, 0.00018, 0.0001, 0.00019, 0.00019]),
        count=torch.ones(5),
    )
    state["fallback_views"][:] = torch.tensor([3, 3, 3, 2, 3])
    state["fallback_error"][:] = torch.tensor([1., 2., 9., 40., 40.])
    assert strategy._grow_gs(params, optimizers, state, 1) == (0, 2)
    assert sorted(params["means"][-4:, 1].tolist()) == [0, 0, extra_parent, extra_parent]
    assert state["growth_history"][-1]["fallback_added"] == 1
    assert len(params["means"]) == strategy.cap_max
    assert not state["fallback_views"].any()
    assert not state["fallback_error"].any()


def test_fallback_counts_only_new_cameras_without_changing_base_observations(monkeypatch):
    monkeypatch.setattr(
        "gsplat.strategy.budget.rasterize_top_contributing_gaussian_ids",
        lambda **kwargs: (torch.tensor([[[[0]]]]), torch.ones(1, 1, 1, 1)),
    )
    params, _ = make_params(1)
    strategy = BudgetStrategy(
        fallback_rank="residual", fallback_start_iter=1, score_every=1,
        refine_start_iter=0,
    )
    state = strategy.initialize_state()
    info = dict.fromkeys(("conics", "opacities", "means2d"), torch.empty(0))
    info.update(
        isect_offsets=None, flatten_ids=None, width=1, height=1,
        tile_size=16, gaussian_ids=None,
    )
    rgb = torch.ones(1, 1, 1, 3)
    for step, camera in enumerate((5, 5, 9), start=1):
        strategy.observe_image(
            params, state, step, info, rgb, torch.zeros_like(rgb), camera_ids=[camera]
        )
    assert state["score_count"].item() == 3
    assert state["error_mass"].item() == 3
    assert state["fallback_views"].item() == 2
    assert state["fallback_error"].item() == 2


@pytest.mark.parametrize("fraction, eligible_count, step, expected", [
    (0.25, 2, 1, 1),  # Binding cap funds one extra split.
    (0.0, 2, 1, 0),   # Opt out.
    (0.25, 0, 1, 0),  # No demand.
    (0.25, 2, 2, 0),  # Opacity reset.
])
def test_recycling_protects_useful_splats_and_preserves_optimizer_rows(
    fraction, eligible_count, step, expected,
):
    strategy = BudgetStrategy(
        cap_max=6, refine_start_iter=0, refine_stop_iter=3, refine_every=1,
        reset_every=2, split_mode="long_axis", recycle_fraction=fraction,
        recycle_start_iter=1, recycle_min_views=2, error_weight=0,
    )
    params, opts = make_params(6)
    params["means"].data[:, 1] = torch.arange(6)
    sum(p.sum() for p in params.values()).backward()
    for opt in opts.values():
        opt.step()
        opt.zero_grad()
    params["opacities"].data[5] = -10
    state = strategy.initialize_state()
    strategy._ensure_state(params, state)
    state.update(grad2d=torch.zeros(6), count=torch.ones(6))
    state["grad2d"][:eligible_count] = torch.tensor([2., 1.])[:eligible_count]
    if fraction:
        # IDs 0/1 can split. Maintain 3 (one strong view) and 4 (too little
        # evidence). ID 5 is due for ordinary opacity pruning.
        state["recycle_views"][:] = torch.tensor([2., 2., 2., 2., 1., 2.])
        state["recycle_coverage"][:] = torch.tensor([0., 0., 1e-6, 2e-5, 0., 0.])

    before = params["means"].detach().clone()
    assert strategy._grow_gs(params, opts, state, step) == (0, expected)
    assert len(params["means"]) == 6
    assert strategy._prune_gs(params, opts, state, step) == 1
    event = state["growth_history"][-1]
    assert event.get("recycled", 0) == event["added"] == expected
    assert event["after"] == event["before"] - event.get("recycled", 0) + event["added"] - 1
    assert event["after"] == 5
    for name, opt in opts.items():
        assert opt.param_groups[0]["params"][0] is params[name]
        momentum = opt.state[params[name]]["exp_avg"]
        assert momentum.shape == params[name].shape
        if expected:
            assert momentum[:-2].ne(0).all()
            assert momentum[-2:].eq(0).all()
    if expected:
        torch.testing.assert_close(params["means"][:3], before[[1, 3, 4]])
        torch.testing.assert_close(params["means"][-2:].mean(0), before[0])
        assert not state["recycle_views"].any()
        assert not state["recycle_coverage"].any()


def test_recycling_uses_peak_coverage_of_distinct_unmasked_views(monkeypatch):
    ids = torch.tensor([[[[0, 1], [0, 1]]]])
    weights = torch.tensor([[[[0.2, 0.1], [0.4, 0.05]]]])
    monkeypatch.setattr(
        "gsplat.strategy.budget.rasterize_top_contributing_gaussian_ids",
        lambda **kwargs: (ids, weights),
    )
    strategy = BudgetStrategy(
        refine_start_iter=0, refine_every=4, score_every=1, error_weight=0,
        split_mode="long_axis", recycle_fraction=0.1, recycle_start_iter=4,
        reset_every=4,
    )
    params, _ = make_params(2)
    state = strategy.initialize_state()
    info = dict.fromkeys(("conics", "opacities", "means2d"), torch.empty(0))
    info.update(isect_offsets=None, flatten_ids=None, width=2, height=1,
                tile_size=16, gaussian_ids=None)
    rgb = torch.ones(1, 1, 2, 3)
    masks = torch.tensor([[[True, False]]])
    strategy.observe_image(params, state, 1, info, rgb, rgb, masks, camera_ids=[5])
    strategy.observe_image(params, state, 2, info, rgb, rgb, camera_ids=[5])
    torch.testing.assert_close(state["recycle_coverage"], torch.tensor([0.1, 0.05]))
    assert state["recycle_views"].tolist() == [1, 1]
    strategy.observe_image(params, state, 3, info, rgb, rgb, camera_ids=[9])
    torch.testing.assert_close(state["recycle_coverage"], torch.tensor([0.3, 0.075]))
    assert state["recycle_views"].tolist() == [2, 2]
    strategy.observe_image(params, state, 5, info, rgb, rgb, masks, camera_ids=[5])
    torch.testing.assert_close(state["recycle_coverage"], torch.tensor([0.1, 0.05]))
    assert state["recycle_views"].tolist() == [1, 1]


def test_multiview_ranking_requires_persistence_and_children_start_without_evidence():
    strategy = BudgetStrategy(
        cap_max=5, refine_start_iter=0, refine_stop_iter=3, refine_every=1,
        error_weight=0, split_mode="long_axis", multiview_weight=4,
    )
    params, opts = make_params(4)
    params["means"].data[:, 0] = torch.arange(4)
    state = strategy.initialize_state()
    strategy._ensure_state(params, state)
    state.update(grad2d=torch.tensor([2., 1., 0., 0.]), count=torch.ones(4))
    for step in (1, 2):
        state["allocation_views"][:] = 4
        state["allocation_high_views"][:] = torch.tensor([3. if step == 2 else 1., 4., 0., 0.])
        state["allocation_residual"][:] = torch.tensor([10., 1., 0., 0.])
        strategy._grow_gs(params, opts, state, step)
    assert len(params["means"]) == 5
    torch.testing.assert_close(params["means"][-2:, 0].mean(), torch.tensor(1.))
    assert state["growth_history"][-1]["persistent_selected"] == 1
    assert state["allocation_streak"].tolist() == [1, 0, 0, 0, 0]


def test_multiview_attribution_uses_first_camera_and_ignores_masked_error(monkeypatch):
    ids = torch.tensor([[[[0, 1], [0, 1]]]])
    weights = torch.tensor([[[[0.6, 0.3], [0.9, 0.1]]]])
    monkeypatch.setattr(
        "gsplat.strategy.budget.rasterize_top_contributing_gaussian_ids",
        lambda **kwargs: (ids, weights),
    )
    strategy = BudgetStrategy(multiview_weight=1., refine_start_iter=0, score_every=1)
    params, _ = make_params(2)
    state = strategy.initialize_state()
    info = dict.fromkeys(("conics", "opacities", "means2d"), torch.empty(0))
    info.update(isect_offsets=None, flatten_ids=None, width=2, height=1,
                tile_size=16, gaussian_ids=None)
    truth = torch.zeros(1, 1, 2, 3)
    prediction = torch.tensor([[[[0.02] * 3, [1.] * 3]]])
    mask = torch.tensor([[[True, False]]])
    strategy.observe_image(params, state, 1, info, prediction, truth, mask, camera_ids=[5])
    strategy.observe_image(params, state, 2, info, prediction, truth, camera_ids=[5])
    strategy.observe_image(params, state, 3, info, prediction, truth, camera_ids=[9])
    assert state["score_count"].tolist() == [3, 3]
    assert state["allocation_views"].tolist() == [2, 2]
    assert state["allocation_high_views"].tolist() == [1, 1]
    torch.testing.assert_close(state["allocation_overlap"], torch.tensor([0., 2.]))


def test_compression_enforces_budget_and_prioritizes_edge_preservation():
    strategy = BudgetStrategy(
        cap_max=6, refine_start_iter=0, refine_stop_iter=7, refine_every=1,
        split_mode="long_axis", recycle_fraction=0.1, contribution_pruning=True,
        compression_peak_iter=2, compression_schedule=((3, 6), (4, 4), (6, 3)),
    )
    params, opts = make_params(6)
    params["means"].data[:, 0] = torch.arange(6)
    state = strategy.initialize_state()
    strategy._ensure_state(params, state)
    state.update(grad2d=torch.zeros(6), count=torch.ones(6))
    assert [strategy.target_count(2, s) for s in (0, 2, 3, 4, 6, 8)] == [2, 6, 6, 4, 3, 3]
    # These splats appear weak by opacity/coverage, but they cover visible edges.
    params["opacities"].data[:3] = -1
    for step in (4, 6):
        state["allocation_views"].fill_(3)
        state["allocation_edge"][:3] = 0.15
        assert strategy._grow_gs(params, opts, state, step) == (0, 0)
        assert strategy._prune_gs(params, opts, state, step) == 0
    assert params["means"][:, 0].tolist() == [0, 1, 2]
    assert [e["compressed"] for e in state["growth_history"]] == [2, 1]
    assert [e["compression_protected_removed"] for e in state["growth_history"]] == [0, 0]
    assert all(opt.param_groups[0]["params"][0] is params[k] for k, opt in opts.items())


def test_adaptive_growth_reserves_new_slots_for_persistent_error():
    strategy = BudgetStrategy(
        cap_max=10, refine_start_iter=0, refine_stop_iter=8, refine_every=1,
        split_mode="long_axis", error_weight=0, multiview_weight=1,
        adaptive_warmup=(1, 6), adaptive_growth_fraction=0.4,
    )
    params, opts = make_params(6)
    params["means"].data[:, 0] = torch.arange(6)
    state = strategy.initialize_state()
    strategy._ensure_state(params, state)
    for step, supported in enumerate(((), (1, 2, 3), (1, 2, 3), (), range(8), range(8), range(10)), 1):
        n = len(params["means"])
        state.update(grad2d=torch.ones(n), count=torch.ones(n))
        state["grad2d"][0] = 100
        state["allocation_views"].fill_(3)
        state["allocation_high_views"][list(supported)] = 3
        state["allocation_residual"][list(supported)] = 0.1
        strategy._grow_gs(params, opts, state, step)
        if step == 3:
            # The high-gradient parent at x=0 loses to persistent error.
            assert params["means"][0, 0].item() == 0
            assert state["growth_history"][-1]["persistent_selected"] == 2
        assert len(params["means"]) == state["growth_history"][-1]["target"]
    assert [e["target"] for e in state["growth_history"]] == [6, 6, 8, 8, 8, 10, 10]
    assert [e["adaptive_slots"] for e in state["growth_history"][1:]] == [0, 2, 0, 0, 2, 0]


def test_adaptive_growth_uses_ordinary_candidates_without_persistent_votes():
    strategy = BudgetStrategy(
        cap_max=11, refine_start_iter=0, refine_stop_iter=7, refine_every=1,
        split_mode="long_axis", error_weight=0, multiview_weight=1,
        adaptive_warmup=(1, 8), adaptive_growth_fraction=0.25,
        adaptive_candidate_fraction=0.5,
    )
    params, opts = make_params(6)
    state = strategy.initialize_state()
    strategy._ensure_state(params, state)

    # First underfill the warmup, then use existing headroom before opening slots.
    for step, candidate_count in enumerate((0, 4, 8, 10, 11, 0), start=1):
        n = len(params["means"])
        assert candidate_count <= n
        state.update(grad2d=torch.zeros(n), count=torch.ones(n))
        state["grad2d"][:candidate_count] = 1
        strategy._grow_gs(params, opts, state, step)

    events = state["growth_history"][1:]
    assert [e["target"] for e in events] == [8, 10, 11, 11, 11]
    assert [e["adaptive_slots"] for e in events] == [0, 2, 1, 0, 0]
    assert [e["adaptive_capacity_demand"] for e in events] == [0, 4, 5, 6, 0]
    assert all(e["persistent_selected"] == 0 for e in events)
    assert len(params["means"]) == 11


def test_contribution_donors_protect_edges_streaks_and_strong_views():
    strategy = BudgetStrategy(
        cap_max=6, split_mode="long_axis", recycle_fraction=0.5, recycle_start_iter=1,
        contribution_pruning=True,
    )
    params, _ = make_params(6)
    state = strategy.initialize_state()
    strategy._ensure_state(params, state)
    state["recycle_views"].fill_(3)
    state["recycle_coverage"][:] = torch.tensor([0., 0., 1e-7, 1e-7, 2e-6, 2e-5])
    state["allocation_edge"][2] = 0.2
    state["allocation_streak"][3] = 2
    eligible = torch.tensor([True, True, False, False, False, False])
    donors, candidates = strategy._recycling_donors(params, state, eligible, 20, 6, 2)
    assert candidates == 1
    assert donors.tolist() == [4]


def test_fused_recycling_matches_separate_parameter_and_scene_edits():
    from gsplat.scene import GaussianScene

    def grow(fused):
        strategy = BudgetStrategy(
            cap_max=5, refine_start_iter=0, refine_stop_iter=2, refine_every=1,
            split_mode="long_axis", error_weight=0, recycle_fraction=0.4,
            recycle_start_iter=1, fused_recycling=fused,
        )
        params, _ = make_params(5)
        scene = GaussianScene.from_splats(params, id="test")
        params = scene.splats
        scene.signal["lineage"] = torch.arange(5)
        opts = {k: torch.optim.Adam([v]) for k, v in params.items()}
        sum(p.sum() for p in params.values()).backward()
        for opt in opts.values():
            opt.step()
            opt.zero_grad()
        state = strategy.initialize_state()
        strategy._ensure_state(params, state)
        state.update(grad2d=torch.tensor([1., 0., 5., 0., 0.]), count=torch.ones(5))
        state["recycle_views"][:] = torch.tensor([3., 3., 3., 4., 1.])
        state["recycle_coverage"][:] = torch.tensor([0., 2e-6, 0., 1e-6, 0.])
        assert strategy._grow_gs(params, opts, state, 1, scene) == (0, 2)
        assert scene.signal["lineage"].tolist() == [4, 0, 2, 0, 2]
        return {key: (value, opts[key].state[value]["exp_avg"]) for key, value in params.items()}

    original, fused = grow(False), grow(True)
    torch.testing.assert_close(original, fused, rtol=0, atol=0)


def test_convergence_mask_refreshes_and_split_probe_revisits_matching_pixels():
    from gsplat.strategy.allocation import SplitResidualProbe

    strategy = BudgetStrategy(multiview_weight=1, converged_refresh_every=5)
    params, _ = make_params(3)
    state = strategy.initialize_state()
    strategy._ensure_state(params, state)
    state["allocation_converged"][:] = torch.tensor([2, 1, 0])
    visible = torch.tensor([True, True, False])
    assert strategy.optimizer_visibility(state, 6, visible).tolist() == [False, True, False]
    assert strategy.optimizer_visibility(state, 10, visible).tolist() == visible.tolist()
    assert strategy.optimizer_visibility(state, strategy.refine_stop_iter, visible).tolist() == visible.tolist()

    probe = SplitResidualProbe(1)
    truth = torch.zeros(1, 1, 2, 3)
    prediction = torch.tensor([[[[0.7] * 3, [0.2] * 3]]])
    probe.sample(10, [1], torch.tensor([[[[0], [1]]]]), prediction.mean(-1))
    probe.mark_split(10, torch.tensor([True, False]))
    probe.revisit(11, [2], prediction * 0.5, truth, 5, 100)
    assert not probe.records
    probe.revisit(12, [1], prediction * 0.5, truth, 5, 100)
    assert len(probe.records) == 1
    assert probe.records[0]["pixels"] == 1
    assert probe.records[0]["after_l1"] == pytest.approx(0.35)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("packed", [True, False])
def test_absgrad_recovers_cancelled_pixel_gradients_in_budget_strategy(packed):
    from gsplat.rendering import rasterization

    params, optimizers = make_params(1, "cuda")
    params["means"].data[0, 2] = 3
    params["scales"].data.fill_(-2)
    params["colors"].data.fill_(0.5)
    strategy = BudgetStrategy(absgrad=True, grow_grad2d=0.0008)
    state = strategy.initialize_state()
    colors, _, info = rasterization(
        means=params["means"], quats=params["quats"],
        scales=params["scales"].exp(), opacities=params["opacities"].sigmoid(),
        colors=params["colors"], viewmats=torch.eye(4, device="cuda")[None],
        Ks=torch.tensor([[[30., 0., 8.], [0., 30., 8.], [0., 0., 1.]]], device="cuda"),
        width=16, height=16, packed=packed, absgrad=True,
    )
    strategy.step_pre_backward(params, optimizers, state, 0, info)
    # Symmetric pixels cancel the signed positional gradient at the image center.
    colors.mean().backward()
    signed = info["means2d"].grad.norm().item() * 8
    strategy._update_state(params, state, info, packed=packed)
    absolute = (state["grad2d"] / state["count"]).item()
    assert signed < strategy.grow_grad2d < absolute


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_packed_and_dense_error_attribution_agree():
    from gsplat.rendering import rasterization

    params, _ = make_params(2, "cuda")
    params["means"].data[:] = torch.tensor([[0., 0., 3.], [0.1, 0., 3.2]], device="cuda")
    params["scales"].data.fill_(-2)
    params["colors"].data.fill_(0.5)
    strategy = BudgetStrategy(cap_max=3, refine_start_iter=0, score_every=1)
    scores = []
    for packed in (False, True):
        colors, _, info = rasterization(
            means=params["means"], quats=params["quats"],
            scales=params["scales"].exp(), opacities=params["opacities"].sigmoid(),
            colors=params["colors"], viewmats=torch.eye(4, device="cuda")[None],
            Ks=torch.tensor([[[30., 0., 8.], [0., 30., 8.], [0., 0., 1.]]], device="cuda"),
            width=16, height=16, packed=packed)
        state = strategy.initialize_state()
        strategy.observe_image(params, state, 0, info, colors, torch.zeros_like(colors))
        scores.append(state["error_mass"])
        assert state["error_mass"].sum() > 0
    torch.testing.assert_close(scores[0], scores[1], atol=1e-5, rtol=1e-5)
    state = strategy.initialize_state()
    strategy.edge_weight = 1
    strategy.observe_image(params, state, 0, info, colors, torch.zeros_like(colors),
                           masks=torch.zeros(colors.shape[:-1], device="cuda", dtype=torch.bool))
    assert state["error_mass"].sum() == 0
    assert state["score_count"].sum() == 0
    assert state["edge_mass"].sum() == 0
