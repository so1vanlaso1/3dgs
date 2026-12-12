"""Budgeted densification using statistics from existing training views.

Inspired by Taming 3DGS; this is an experimental adaptation, not a reproduction.
The contributor query retains only the strongest K contributors per pixel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Literal

import torch
import torch.nn.functional as F

from gsplat.cuda._wrapper import rasterize_top_contributing_gaussian_ids

from . import allocation
from .default import DefaultStrategy
from .ops import duplicate, remove, split


@dataclass
class BudgetStrategy(DefaultStrategy):
    """Limit growth and rank eligible parents by gradient and attributed error.

    Call :meth:`observe_image` before backward/optimizer updates, with the
    projections and images from the same render. DefaultStrategy's callbacks
    retain their existing semantics. The cap bounds live Gaussian count;
    structural updates still temporarily allocate old and replacement tensors.
    Set the cap to None to grow every eligible parent.
    """

    cap_max: int | None = 700_000
    score_every: int = 10
    top_contributors: int = 4
    gradient_weight: float = 1.0
    error_weight: float = 1.0
    edge_weight: float = 0.0
    split_mode: Literal["random", "long_axis"] = "random"
    split_distance: float = 0.45
    opacity_reduction: float = 0.6
    # Separate child generation from the treatment of normally cloned parents.
    clone_policy: Literal["method_default", "clone", "split"] = "method_default"
    # Optional second route to growth when the ordinary candidate pool underfills.
    fallback_rank: Literal["off", "gradient", "residual"] = "off"
    fallback_start_iter: int = 5000
    fallback_max: int = 512
    fallback_min_views: int = 3
    # Maximum fraction of the scheduled count to replace at each binding event.
    recycle_fraction: float = 0.0
    recycle_start_iter: int = 5000
    recycle_min_views: int = 3
    # Largest allowed top-K compositing weight sum in any observed view,
    # expressed as a fraction of that view's full raster area.
    recycle_max_coverage: float = 1e-5
    multiview_weight: float = 0.0
    multiview_min_views: int = 3
    multiview_min_fraction: float = 0.35
    multiview_min_error: float = 0.05
    multiview_min_windows: int = 2
    contribution_pruning: bool = False
    prune_edge_threshold: float = 0.10
    # (step, count) pairs. The first pair ends growth; the last ends compression.
    compression_schedule: tuple[tuple[int, int], ...] = ()
    compression_peak_iter: int | None = None
    # (step, count) ends the initial growth ramp. Beyond it, open capacity for
    # persistent errors and optionally for a share of ordinary split candidates.
    adaptive_warmup: tuple[int, int] | None = None
    adaptive_growth_fraction: float = 0.05
    adaptive_candidate_fraction: float = 0.0
    fused_recycling: bool = False
    split_probe_pixels: int = 0
    profile_start_iter: int | None = None
    # Keep every Nth optimizer step fully active even for low-error splats.
    converged_refresh_every: int = 0

    def __post_init__(self):
        if self.split_mode not in ("random", "long_axis"):
            raise ValueError(f"Unknown split mode: {self.split_mode}")
        if self.clone_policy not in ("method_default", "clone", "split"):
            raise ValueError(f"Unknown clone policy: {self.clone_policy}")
        if self.fallback_rank not in ("off", "gradient", "residual"):
            raise ValueError(f"Unknown fallback ranking: {self.fallback_rank}")
        if self.fallback_start_iter < 0 or self.fallback_max < 1 or self.fallback_min_views < 1:
            raise ValueError("Fallback start must be nonnegative and limits positive")
        if not 0 < self.split_distance <= 0.5 or not 0 < self.opacity_reduction < 1:
            raise ValueError("Require 0 < split_distance <= 0.5 and 0 < opacity_reduction < 1")
        if self.split_mode == "long_axis" and self.revised_opacity:
            raise ValueError("Long-Axis Split uses its own opacity reduction")
        if (self.cap_max is not None and self.cap_max < 1) or self.score_every < 1:
            raise ValueError("cap_max and score_every must be positive")
        if not 1 <= self.top_contributors <= 8:
            raise ValueError("top_contributors must be between 1 and 8")
        weights = (self.gradient_weight, self.error_weight, self.edge_weight)
        if any(not math.isfinite(w) or w < 0 for w in weights) or not any(weights):
            raise ValueError("Score weights must be finite, nonnegative, and not all zero")
        if self.refine_every < 1 or self.reset_every < 1:
            raise ValueError("Refinement and opacity-reset intervals must be positive")
        if not 0 <= self.recycle_fraction < 1 or not 0 < self.recycle_max_coverage <= 1:
            raise ValueError("Invalid recycling fraction or coverage")
        if self.recycle_start_iter < 0 or self.recycle_min_views < 2:
            raise ValueError("Recycling requires a nonnegative start and at least two views")
        if self.recycle_fraction and (
            self.cap_max is None or self.split_mode != "long_axis" or self.clone_policy == "clone"
        ):
            raise ValueError("Recycling requires a finite cap and Long-Axis Split for all parents")
        if (
            not math.isfinite(self.multiview_weight) or self.multiview_weight < 0
            or self.multiview_min_views < 2 or not 1 <= self.multiview_min_windows <= 8
            or not 0 < self.multiview_min_fraction <= 1
            or not 0 < self.multiview_min_error <= 1
            or not 0 < self.prune_edge_threshold <= 4
        ):
            raise ValueError("Invalid multi-view allocation settings")
        if self.multiview_weight and self.cap_max is None:
            raise ValueError("Multi-view ranking requires a finite budget")
        if self.contribution_pruning and not self.recycle_fraction:
            raise ValueError("Contribution pruning requires recycling")
        if self.fused_recycling and not self.recycle_fraction:
            raise ValueError("Fused recycling requires recycling")
        if self.split_probe_pixels < 0 or (self.profile_start_iter is not None and self.profile_start_iter < 0):
            raise ValueError("Probe size and profiling start must be nonnegative")
        if self.converged_refresh_every and (
            self.converged_refresh_every < 2 or not self.tracks_allocation
        ):
            raise ValueError("Converged-region skipping requires multi-view evidence and periodic updates")
        if self.adaptive_warmup is not None:
            step, count = self.adaptive_warmup
            if (
                not self.multiview_weight or self.cap_max is None or self.compression_schedule
                or not self.refine_start_iter < step < self.refine_stop_iter
                or step % self.refine_every
                or step % self.reset_every < self.pause_refine_after_reset
                or not 0 < count <= self.cap_max
                or not 0 < self.adaptive_growth_fraction <= 1
            ):
                raise ValueError("Adaptive growth requires multi-view ranking and a valid warmup within the hard limit")
        if not 0 <= self.adaptive_candidate_fraction <= 1 or (
            self.adaptive_candidate_fraction and self.adaptive_warmup is None
        ):
            raise ValueError("Adaptive candidate fraction must be in [0, 1] and requires adaptive growth")
        if self.compression_peak_iter is not None and (
            not self.compression_schedule
            or not self.refine_start_iter < self.compression_peak_iter < self.compression_schedule[0][0]
            or self.compression_peak_iter % self.refine_every
            or self.compression_peak_iter % self.reset_every < self.pause_refine_after_reset
        ):
            raise ValueError("Compression peak must be a refinement event before compression")
        if self.compression_schedule:
            schedule = self.compression_schedule
            if (
                not self.contribution_pruning or len(schedule) < 2
                or schedule[0][1] != self.cap_max
                or any(
                    not self.refine_start_iter < step < self.refine_stop_iter
                    or step % self.refine_every
                    or step % self.reset_every < self.pause_refine_after_reset
                    or count < 1 for step, count in schedule
                )
                or any(a >= b or x < y for ((a, x), (b, y)) in zip(schedule, schedule[1:]))
            ):
                raise ValueError("Compression needs contribution pruning and decreasing caps at refinement steps")

    @property
    def tracks_allocation(self) -> bool:
        return self.multiview_weight > 0 or self.contribution_pruning

    @property
    def needs_camera_ids(self) -> bool:
        return (
            self.fallback_rank != "off" or self.recycle_fraction > 0
            or self.tracks_allocation or self.split_probe_pixels > 0
        )

    def initialize_state(self, scene_scale: float = 1.0) -> Dict[str, Any]:
        state = super().initialize_state(scene_scale)
        state.update(
            initial_count=None,
            error_mass=None,
            edge_mass=None,
            score_count=None,
            growth_history=[],
        )
        if self.profile_start_iter is not None:
            state["allocation_profile"] = allocation.AllocationProfiler(self.profile_start_iter)
        if self.split_probe_pixels:
            state["split_probe"] = allocation.SplitResidualProbe(self.split_probe_pixels)
        return state

    def _ensure_state(self, params, state):
        if state["initial_count"] is None:
            n = len(params["means"])
            if self.cap_max is not None and n > self.cap_max:
                raise ValueError(
                    f"Initial count {n} exceeds Gaussian budget {self.cap_max}"
                )
            state["initial_count"] = n
            for key in ("error_mass", "edge_mass", "score_count"):
                state[key] = torch.zeros(n, device=params["means"].device)
            if self.fallback_rank != "off":
                state["fallback_error"] = torch.zeros_like(state["error_mass"])
                state["fallback_views"] = torch.zeros_like(state["score_count"])
                state["fallback_seen"] = set()
            if self.recycle_fraction:
                state["recycle_coverage"] = torch.zeros_like(state["score_count"])
                state["recycle_views"] = torch.zeros_like(state["score_count"])
                state["recycle_seen"] = set()
            if self.tracks_allocation:
                for key in ("views", "high_views", "residual", "edge", "overlap", "streak"):
                    state[f"allocation_{key}"] = torch.zeros_like(state["score_count"])
                if self.converged_refresh_every:
                    state["allocation_converged"] = torch.zeros_like(state["score_count"])
                state["allocation_seen"] = set()

    def optimizer_visibility(self, state, step, visibility):
        if (
            self.converged_refresh_every and step < self.refine_stop_iter
            and step % self.converged_refresh_every != 0 and step % self.reset_every != 0
        ):
            converged = state["allocation_converged"] >= self.multiview_min_windows
            return visibility & ~converged.reshape_as(visibility)
        return visibility

    def _update_state(self, params, state, info, packed=False):
        self._ensure_state(params, state)
        super()._update_state(params, state, info, packed=packed)

    @staticmethod
    def _accumulate(
        state, ids, weights, pixel_error, pixel_edges=None,
        first_views=(), first_recycle_views=(), first_allocation_views=(), residual_threshold=0.05,
    ):
        """Accumulate global Gaussian IDs, ignoring padded/zero-weight entries."""
        weights = weights.detach()
        valid = (ids >= 0) & torch.isfinite(weights) & (weights > 0)
        gs_ids = ids[valid].long()
        contributions = weights[valid]
        errors = pixel_error.detach().unsqueeze(-1).expand_as(weights)[valid]
        state["error_mass"].index_add_(0, gs_ids, contributions * errors)
        if pixel_edges is not None:
            edges = pixel_edges.detach().unsqueeze(-1).expand_as(weights)[valid]
            state["edge_mass"].index_add_(0, gs_ids, contributions * edges)
        # Count contributing views, rather than projected visibility or pixel hits.
        observed_ids = ids.masked_fill(~valid, -1)
        for view, view_ids in enumerate(observed_ids):
            track_allocation = first_allocation_views and first_allocation_views[view]
            if track_allocation:
                mass, visible = allocation.accumulate_view(
                    state, view_ids, weights[view], pixel_error[view],
                    None if pixel_edges is None else pixel_edges[view], residual_threshold,
                )
                state["score_count"].add_(visible)
            else:
                unique_ids = view_ids[view_ids >= 0].unique().long()
                state["score_count"][unique_ids] += 1
            if first_views and first_views[view]:
                keep = valid[view]
                if track_allocation:
                    state["fallback_views"].add_(visible)
                else:
                    state["fallback_views"][unique_ids] += 1
                view_errors = pixel_error[view].detach().unsqueeze(-1).expand_as(weights[view])
                state["fallback_error"].index_add_(
                    0, view_ids[keep].long(), weights[view][keep] * view_errors[keep]
                )
            if first_recycle_views and first_recycle_views[view]:
                coverage = state["recycle_coverage"]
                if track_allocation:
                    per_view = mass / pixel_error[view].numel()
                else:
                    per_view = torch.zeros_like(coverage)
                    keep = valid[view]
                    per_view.index_add_(
                        0, view_ids[keep].long(), weights[view][keep] / pixel_error[view].numel()
                    )
                torch.maximum(coverage, per_view, out=coverage)
                if track_allocation:
                    state["recycle_views"].add_(visible)
                else:
                    state["recycle_views"][unique_ids] += 1

    @staticmethod
    def _first_views(seen, camera_ids):
        first_views = []
        for camera_id in camera_ids:
            first_views.append(camera_id not in seen)
            seen.add(camera_id)
        return first_views

    @staticmethod
    def _clear_recycling_evidence(state):
        state["recycle_coverage"].zero_()
        state["recycle_views"].zero_()
        state["recycle_seen"].clear()

    @torch.no_grad()
    def observe_image(self, params, state, step, info, colors, pixels, masks=None, *, camera_ids=None):
        """Attribute detached pixel errors using the existing render's projections."""
        self._ensure_state(params, state)
        probe = state.get("split_probe")
        if probe is not None:
            if camera_ids is None or len(camera_ids) != len(colors):
                raise ValueError("Split diagnostics require one training camera ID per image")
            probe.revisit(step, list(camera_ids), colors, pixels, self.refine_every, self.reset_every)
        # Accumulate the window leading up to the first enabled refinement.
        track_fallback = (
            self.fallback_rank != "off"
            and step > self.fallback_start_iter - self.refine_every
        )
        if self.recycle_fraction and step > 1 and (step - 1) % self.reset_every == 0:
            self._clear_recycling_evidence(state)
        if self.tracks_allocation and step > 1 and (step - 1) % self.reset_every == 0:
            allocation.clear_window(state)
            state["allocation_streak"].zero_()
            if self.converged_refresh_every:
                state["allocation_converged"].zero_()
        track_recycling = (
            self.recycle_fraction > 0
            and step > self.recycle_start_iter - self.refine_every
            and step % self.reset_every != 0
        )
        if (
            (self.cap_max is None and not track_fallback)
            or step < self.refine_start_iter
            or step >= self.refine_stop_iter
            or step % self.score_every
            or (self.error_weight == 0 and self.edge_weight == 0
                and not track_fallback and not track_recycling and not self.tracks_allocation
                and probe is None)
        ):
            return
        if colors.ndim != 4 or colors.shape != pixels.shape:
            raise ValueError("Expected matching [C,H,W,3] training images")
        first_views = []
        first_recycle_views = []
        first_allocation_views = []
        if track_fallback or track_recycling or self.tracks_allocation:
            if camera_ids is None or len(camera_ids) != len(colors):
                raise ValueError("Multi-view scoring requires one training camera ID per image")
            if track_fallback:
                first_views = self._first_views(state["fallback_seen"], camera_ids)
            if track_recycling:
                first_recycle_views = self._first_views(state["recycle_seen"], camera_ids)
            if self.tracks_allocation and step % self.reset_every != 0:
                first_allocation_views = self._first_views(state["allocation_seen"], camera_ids)
        profile = state.get("allocation_profile")
        device = colors.device
        sample = profile.begin("contributors", step, device) if profile else None
        ids, weights = rasterize_top_contributing_gaussian_ids(
            means2d=info["means2d"].detach(),
            conics=info["conics"].detach(),
            opacities=info["opacities"].detach(),
            tile_offsets=info["isect_offsets"],
            flatten_ids=info["flatten_ids"],
            image_width=info["width"],
            image_height=info["height"],
            tile_size=info["tile_size"],
            num_depth_samples=self.top_contributors,
        )
        if profile:
            profile.end("contributors", sample)
        sample = profile.begin("attribution", step, device) if profile else None
        valid = ids >= 0
        if info["gaussian_ids"] is not None:
            # Packed contributor IDs index projected entries, not global splats.
            ids = ids.long()
            ids[valid] = info["gaussian_ids"][ids[valid]].long()
        errors = (colors.detach() - pixels.detach()).abs().mean(-1)
        edges = None
        if self.edge_weight or self.contribution_pruning:
            gray = pixels.detach().mean(-1).unsqueeze(1)
            kernel = gray.new_tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]])[None, None]
            edges = F.conv2d(
                F.pad(gray, (1, 1, 1, 1), mode="replicate"), kernel
            ).abs()[:, 0]
        if masks is not None:
            ids = ids.masked_fill(~masks.bool().unsqueeze(-1), -1)
        self._accumulate(
            state, ids, weights, errors, edges, first_views, first_recycle_views,
            first_allocation_views, self.multiview_min_error,
        )
        if profile:
            profile.end("attribution", sample)
        if (probe is not None and step > self.refine_start_iter and step % self.refine_every == 0
                and step % self.reset_every and step % self.reset_every >= self.pause_refine_after_reset):
            probe.sample(step, camera_ids, ids, errors)

    def _fallback_candidates(self, state, grads, eligible, opaque):
        views = state["fallback_views"]
        residual = state["fallback_error"] / views.clamp_min(1)
        supported = (
            (views >= self.fallback_min_views) & torch.isfinite(residual) & (residual > 0)
        )
        candidates = (
            ~eligible & opaque & torch.isfinite(grads)
            & (grads <= self.grow_grad2d) & supported
        ).nonzero().flatten()
        return candidates, residual

    def _recycling_donors(self, params, state, eligible, step, target, unmet_demand):
        limit = min(math.floor(target * self.recycle_fraction), unmet_demand)
        if limit <= 0 or step < self.recycle_start_iter or step % self.reset_every == 0:
            return torch.empty(0, dtype=torch.long, device=eligible.device), 0
        coverage = state["recycle_coverage"]
        allowed = (
            ~eligible
            & ~self._prune_mask(params, state, step)
            & (state["recycle_views"] >= self.recycle_min_views)
            & (coverage <= self.recycle_max_coverage)
        )
        if self.contribution_pruning:
            allowed &= ~self._protected_from_pruning(state)
            overlap = state["allocation_overlap"] / state["allocation_views"].clamp_min(1)
            coverage = coverage / (1 + overlap)
        candidates = allowed.nonzero().flatten()
        count = min(limit, len(candidates))
        donors = candidates[coverage[candidates].topk(count, largest=False, sorted=False).indices]
        return donors, len(candidates)

    def _protected_from_pruning(self, state):
        return (
            (state["allocation_edge"] >= self.prune_edge_threshold)
            | (state["allocation_streak"] >= self.multiview_min_windows)
        )

    def _compress(self, params, optimizers, state, target, scene):
        n = len(params["means"])
        count = max(0, n - target)
        protected_removed = 0
        if count:
            views = state["allocation_views"]
            observed = views > 0
            protected = self._protected_from_pruning(state)
            overlap = state["allocation_overlap"] / views.clamp_min(1)
            coverage = state["recycle_coverage"] / (1 + overlap)
            importance = (
                self._normalize(coverage, observed)
                + views.div(self.multiview_min_views).clamp_max(1)
                + self._normalize(state["allocation_edge"], observed)
                + state["allocation_streak"]
            )
            # Every protected splat ranks above every unprotected splat. Opacity
            # distinguishes weakly observed splats with otherwise equal scores.
            importance += protected.float() * 64
            importance += 0.01 * params["opacities"].sigmoid().flatten()
            selected = importance.topk(count, largest=False, sorted=False).indices
            protected_removed = int(protected[selected].sum())
            discard = torch.zeros_like(protected)
            discard[selected] = True
            remove(params, optimizers, state, discard, scene=scene)
        return count, protected_removed

    def target_count(self, initial_count: int, step: int) -> int | None:
        if self.cap_max is None:
            return None
        stop = self.refine_stop_iter
        goal = self.cap_max
        if self.adaptive_warmup is not None:
            warmup_step, warmup_count = self.adaptive_warmup
            stop = warmup_step + 1
            goal = max(initial_count, warmup_count)
        if self.compression_schedule:
            stop = self.compression_schedule[0][0]
            if step >= stop:
                for (left, high), (right, low) in zip(
                    self.compression_schedule, self.compression_schedule[1:]
                ):
                    if step <= right:
                        return high - ((high - low) * (step - left) // (right - left))
                return self.compression_schedule[-1][1]
            if self.compression_peak_iter is not None:
                stop = self.compression_peak_iter + 1
        # Match DefaultStrategy's strict start/stop and reset-pause conditions.
        events = [
            s
            for s in range(
                (self.refine_start_iter // self.refine_every + 1) * self.refine_every,
                stop,
                self.refine_every,
            )
            if s % self.reset_every >= self.pause_refine_after_reset
        ]
        if not events:
            return initial_count
        completed = sum(s <= step for s in events)
        u = completed / len(events)
        return min(
            goal,
            math.floor(
                initial_count + (goal - initial_count) * (2 * u - u * u)
            ),
        )

    @staticmethod
    def _normalize(values, eligible):
        values = torch.nan_to_num(
            values, nan=0.0, posinf=0.0, neginf=0.0
        ).clamp_min(0)
        positive = values[eligible & (values > 0)]
        if positive.numel() == 0:
            return torch.zeros_like(values)
        return (values / positive.median().clamp_min(1e-12)).clamp_max(20)

    @torch.no_grad()
    def _grow_gs(self, params, optimizers, state, step, scene=None):
        n = len(params["means"])
        target = self.target_count(state["initial_count"], step)
        profile = state.get("allocation_profile")
        device = params["means"].device
        sample = profile.begin("ranking", step, device) if profile else None
        multiview_stats = {}
        if self.tracks_allocation:
            residual = allocation.finish_window(
                state, self.multiview_min_views, self.multiview_min_fraction
            )
            persistent = state["allocation_streak"] >= self.multiview_min_windows
            multiview_stats["scored_distinct_cameras"] = len(state["allocation_seen"])
        if self.compression_schedule and step >= self.compression_schedule[0][0]:
            if profile:
                profile.end("ranking", sample)
                sample = profile.begin("compression", step, device)
            compressed, protected_removed = self._compress(params, optimizers, state, target, scene)
            if profile:
                profile.end("compression", sample)
            state["growth_history"].append(dict(
                step=step, before=n, target=target, eligible=0, added=0,
                duplicated=0, split=0, split_mode=self.split_mode, clone_policy=self.clone_policy,
                compressed=compressed, compression_protected_removed=protected_removed,
                **multiview_stats,
            ))
            if self.split_probe_pixels:
                state["split_probe"].mark_split(step, None)
            self._clear_window(state)
            return 0, 0
        grads = state["grad2d"] / state["count"].clamp_min(1)
        small = (
            params["scales"].exp().max(-1).values
            <= self.grow_scale3d * state["scene_scale"]
        )
        eligible = grads > self.grow_grad2d
        if step < self.refine_scale2d_stop_iter:
            eligible |= state["radii"] > self.grow_scale2d
        opaque = params["opacities"].sigmoid().flatten() >= self.prune_opa
        eligible &= opaque
        candidates = eligible.nonzero().flatten()
        if self.tracks_allocation:
            multiview_stats["persistent_eligible"] = int((eligible & persistent).sum())
        adaptive_stats = {}
        if self.adaptive_warmup is not None and step > self.adaptive_warmup[0]:
            previous = state.get("adaptive_target", target)
            headroom = previous - n
            persistent_demand = max(0, multiview_stats["persistent_eligible"] - headroom)
            candidate_slots = math.ceil(candidates.numel() * self.adaptive_candidate_fraction)
            # Persistent parents are already part of the eligible pool.
            demand = max(persistent_demand, candidate_slots - headroom)
            increase = min(
                demand, max(1, math.floor(n * self.adaptive_growth_fraction)),
                self.cap_max - previous,
            )
            target = state["adaptive_target"] = previous + increase
            adaptive_stats = dict(
                adaptive_previous_target=previous,
                adaptive_unmet_persistent=persistent_demand,
                adaptive_candidate_slots=candidate_slots,
                adaptive_capacity_demand=demand,
                adaptive_slots=increase,
            )
        if target is None:
            additions = candidates.numel()
            chosen = eligible
        else:
            additions = min(max(0, target - n), candidates.numel())
            chosen = torch.zeros_like(eligible)
        recycled = 0
        recycle_stats = {}
        if self.recycle_fraction:
            donors, donor_count = self._recycling_donors(
                params, state, eligible, step, target, candidates.numel() - additions
            )
            recycled = len(donors)
            additions += recycled
            recycle_stats = dict(
                recycled=recycled, recycle_donor_candidates=donor_count,
                recycle_distinct_cameras=len(state["recycle_seen"]),
            )
        growth_score = None
        if target is not None and additions:
            score = self.gradient_weight * self._normalize(grads, eligible)
            observations = state["score_count"]
            support = (observations / 3).clamp_max(1).sqrt()
            if self.error_weight:
                attributed_error = state["error_mass"] / observations.clamp_min(1)
                score += (
                    self.error_weight
                    * support
                    * self._normalize(attributed_error, eligible)
                )
            if self.edge_weight:
                attributed_edges = state["edge_mass"] / observations.clamp_min(1)
                score += (
                    self.edge_weight
                    * support
                    * self._normalize(attributed_edges, eligible)
                )
            if self.multiview_weight:
                score += self.multiview_weight * self._normalize(
                    residual * persistent, eligible
                )
            if adaptive_stats.get("adaptive_slots") and not self.adaptive_candidate_fraction:
                # The persistent-only policy reserves new slots for its trigger.
                score += persistent * (score.max() + 1)
            selected = candidates[
                score[candidates].topk(additions, sorted=False).indices
            ]
            chosen[selected] = True
            growth_score = score
        if self.tracks_allocation:
            multiview_stats["persistent_selected"] = int((chosen & persistent).sum())
        fallback_stats = {}
        if self.fallback_rank != "off" and step >= self.fallback_start_iter:
            fallback, residual = self._fallback_candidates(state, grads, eligible, opaque)
            available = len(fallback) if target is None else max(0, target - n + recycled - additions)
            extra = min(self.fallback_max, available, len(fallback))
            if extra:
                score = residual if self.fallback_rank == "residual" else grads
                chosen[fallback[score[fallback].topk(extra, sorted=False).indices]] = True
            fallback_stats = dict(
                fallback_candidates=len(fallback),
                fallback_added=extra,
                fallback_distinct_cameras=len(state["fallback_seen"]),
            )
            additions += extra
        replace_clones = self.clone_policy == "split" or (
            self.clone_policy == "method_default" and self.split_mode == "long_axis"
        )
        is_dupli = torch.zeros_like(chosen) if replace_clones else chosen & small
        is_split = chosen.clone() if replace_clones else chosen & ~small
        if step < self.refine_scale2d_stop_iter:
            is_split |= chosen & (state["radii"] > self.grow_scale2d)
            is_dupli &= ~is_split
        if profile:
            profile.end("ranking", sample)
            sample = profile.begin("topology", step, device)
        observer = getattr(scene, "on_growth_selection", None)
        if observer is not None:
            observer(step, target, candidates, growth_score, is_dupli, is_split)
        if self.split_probe_pixels:
            state["split_probe"].mark_split(step, is_split)
        discard = None
        if recycled:
            donors_mask = torch.zeros_like(chosen)
            donors_mask[donors] = True
            if self.fused_recycling:
                discard = donors_mask
            else:
                remove(params, optimizers, state, donors_mask, scene=scene)
                is_dupli, is_split = is_dupli[~donors_mask], is_split[~donors_mask]
        n_dupli, n_split = int(is_dupli.sum()), int(is_split.sum())
        if n_dupli:
            duplicate(params, optimizers, state, is_dupli, scene=scene)
            if self.tracks_allocation:
                state["allocation_streak"][-n_dupli:].zero_()
            if self.converged_refresh_every:
                state["allocation_converged"][-n_dupli:].zero_()
        if n_split:
            if n_dupli:
                is_split = torch.cat(
                    [is_split, torch.zeros(n_dupli, dtype=torch.bool, device=grads.device)]
                )
            split(
                params, optimizers, state, is_split,
                revised_opacity=self.revised_opacity, scene=scene,
                mode=self.split_mode, split_distance=self.split_distance,
                opacity_reduction=self.opacity_reduction, discard=discard,
            )
            if self.tracks_allocation:
                state["allocation_streak"][-2 * n_split:].zero_()
            if self.converged_refresh_every:
                state["allocation_converged"][-2 * n_split:].zero_()
        if profile:
            profile.end("topology", sample)
        state["growth_history"].append(
            dict(step=step, before=n, target=target,
                 eligible=candidates.numel(), added=additions,
                 duplicated=n_dupli, split=n_split, split_mode=self.split_mode,
                 clone_policy=self.clone_policy, **fallback_stats, **recycle_stats,
                 **multiview_stats, **adaptive_stats)
        )
        self._clear_window(state)
        return n_dupli, n_split

    def _clear_window(self, state):
        # New children must not inherit evidence collected for their parent.
        for key in ("error_mass", "edge_mass", "score_count"):
            state[key].zero_()
        if self.fallback_rank != "off":
            state["fallback_error"].zero_()
            state["fallback_views"].zero_()
            state["fallback_seen"].clear()
        if self.recycle_fraction:
            self._clear_recycling_evidence(state)
        if self.tracks_allocation:
            allocation.clear_window(state)

    def _prune_gs(self, params, optimizers, state, step, scene=None):
        pruned = super()._prune_gs(params, optimizers, state, step, scene=scene)
        state["growth_history"][-1].update(pruned=pruned, after=len(params["means"]))
        return pruned
