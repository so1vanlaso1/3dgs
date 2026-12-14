"""Multi-view allocation statistics from detached top-K compositing weights."""

from collections import defaultdict
from statistics import mean, median
from time import perf_counter

import torch


def accumulate_view(state, ids, weights, errors, edges, threshold):
    """Reduce the first scored image from one camera into per-splat statistics."""
    valid = (ids >= 0) & torch.isfinite(weights) & (weights > 0)
    # Compare only valid contributors, even when padded slots have a nonzero weight.
    weight = weights[valid]
    leading_weight = weights.masked_fill(~valid, 0).amax(-1, keepdim=True)
    behind = weight < leading_weight.expand_as(weights)[valid]
    errors = errors.unsqueeze(-1).expand_as(weights)[valid]
    edge_mass = torch.zeros_like(weight)
    if edges is not None:
        edge_mass = weight * edges.unsqueeze(-1).expand_as(weights)[valid]
    signals = torch.stack((weight, weight * errors, edge_mass, weight * behind), -1)
    reduced = weight.new_zeros((len(state["allocation_views"]), 4))
    reduced.index_add_(0, ids[valid].long(), signals)
    mass, residual, edge, overlap = reduced.unbind(-1)
    visible = mass > 0
    average_error = residual / mass.clamp_min(1e-12)
    high_error = visible & (average_error >= threshold)
    state["allocation_views"].add_(visible)
    state["allocation_high_views"].add_(high_error)
    state["allocation_residual"].add_(average_error * high_error)
    edge = edge / mass.clamp_min(1e-12)
    torch.maximum(state["allocation_edge"], edge, out=state["allocation_edge"])
    state["allocation_overlap"].add_(overlap / mass.clamp_min(1e-12))
    return mass, visible


def finish_window(state, min_views, min_fraction):
    views = state["allocation_views"]
    high_views = state["allocation_high_views"]
    supported = (high_views >= min_views) & (high_views >= min_fraction * views)
    streak = state["allocation_streak"]
    streak.add_(1).clamp_max_(8).mul_(supported)
    if "allocation_converged" in state:
        low_error = (views >= min_views) & (high_views == 0)
        state["allocation_converged"].add_(1).clamp_max_(8).mul_(low_error)
    return state["allocation_residual"] / views.clamp_min(1)


def clear_window(state):
    for key in ("views", "high_views", "residual", "edge", "overlap"):
        state[f"allocation_{key}"].zero_()
    state["allocation_seen"].clear()


class AllocationProfiler:
    """Record bounded CPU and CUDA timings without synchronizing training."""

    def __init__(self, start):
        self.start = start
        self.samples = defaultdict(list)

    def begin(self, section, step, device):
        if step < self.start or len(self.samples[section]) >= 200:
            return None
        event = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
        if event is not None:
            event.record()
        return perf_counter(), event

    def end(self, section, sample):
        if sample is None:
            return
        start_cpu, start_gpu = sample
        elapsed = 1000 * (perf_counter() - start_cpu)
        end_gpu = None
        if start_gpu is not None:
            end_gpu = torch.cuda.Event(enable_timing=True)
            end_gpu.record()
        self.samples[section].append((elapsed, start_gpu, end_gpu))

    def results(self):
        result = {}
        for section, samples in self.samples.items():
            if not samples:
                continue
            cpu = [elapsed for elapsed, _, _ in samples]
            gpu = []
            for _, start, end in samples:
                if end is not None:
                    end.synchronize()
                    gpu.append(start.elapsed_time(end))
            result[section] = {
                "samples": len(samples),
                "cpu_mean_ms": mean(cpu), "cpu_median_ms": median(cpu),
                "stream_mean_ms": mean(gpu) if gpu else None,
                "stream_median_ms": median(gpu) if gpu else None,
            }
        return result


class SplitResidualProbe:
    """Revisit the same parent-attributed training pixels after a split event."""

    def __init__(self, limit):
        self.limit = limit
        self.frame = None
        self.pending = None
        self.records = []

    def sample(self, step, cameras, ids, errors):
        self.frame = (step, cameras[0], ids[0], errors[0])

    def mark_split(self, step, split):
        self.pending = None
        frame, self.frame = self.frame, None
        if split is None or frame is None or frame[0] != step:
            return
        _, camera, ids, error = frame
        if not split.any():
            return
        attributed = ((ids >= 0) & split[ids.clamp_min(0).long()]).any(-1)
        locations = attributed.flatten().nonzero().flatten()
        if len(locations):
            stride = (len(locations) + self.limit - 1) // self.limit
            locations = locations[::stride].clone()
            self.pending = (step, camera, locations, float(error.flatten()[locations].mean()))

    def revisit(self, step, cameras, colors, pixels, resize_every, reset_every):
        if self.pending is None:
            return
        original_step, camera, locations, before = self.pending
        if step > original_step + resize_every or step // reset_every != original_step // reset_every:
            self.pending = None
            return
        if camera in cameras and step > original_step:
            index = cameras.index(camera)
            error = (colors[index].reshape(-1, 3)[locations] -
                     pixels[index].reshape(-1, 3)[locations]).abs().mean()
            self.records.append(dict(
                step=original_step, revisit_step=step, camera_id=camera,
                pixels=len(locations), before_l1=before, after_l1=float(error),
            ))
            self.pending = None
