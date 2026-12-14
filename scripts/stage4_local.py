"""Local continuation for registered CF-001B branches (classic, one pinhole camera)."""

import math

import numpy as np
from scipy.spatial import cKDTree
import torch

from gsplat import fully_fused_projection, isect_offset_encode, isect_tiles, rasterize_to_pixels, spherical_harmonics
from gsplat.losses import ssim_loss


def neighbor_ids(run, region):
    xyz = run.splats["means"].detach().cpu().numpy()
    anchors = np.asarray(region["recipients"] + region["donors"])
    _, rows = cKDTree(xyz).query(xyz[anchors], k=8)
    return run.lineage.ids[np.unique(np.r_[anchors, rows.ravel()])]


class LocalAdam:
    """Independent compact Adam state. The full tensors are used for rendering only."""

    def __init__(self, run, ids, next_id):
        self.run = run
        self.active = torch.isin(run.lineage.ids, ids) | (run.lineage.ids >= next_id)
        self.rows = self.active.nonzero().flatten()
        self.optim = {}
        for name, full in run.splats.items():
            old = run.optimizers[name]
            param = torch.nn.Parameter(full[self.rows].detach())
            group = dict(old.param_groups[0], params=[param])
            opt = torch.optim.Adam([group], **old.defaults)
            opt.state[param] = {
                k: (v.clone() if k == "step" else v[self.rows].clone())
                for k, v in old.state[full].items()
            }
            self.optim[name] = opt
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(
            self.optim["means"], gamma=run.scheduler.gamma)
        self.scheduler.load_state_dict(run.scheduler.state_dict())

    @torch.no_grad()
    def step(self):
        for name, full in self.run.splats.items():
            opt = self.optim[name]
            param = opt.param_groups[0]["params"][0]
            param.grad = torch.zeros_like(param) if full.grad is None else full.grad[self.rows]
            full.grad = None
            opt.step()
            full.index_copy_(0, self.rows, param)
            param.grad = None
        self.scheduler.step()

    def frozen_digest(self):
        from run_stage2_a6000 import tensor_sha

        frozen = ~self.active.cpu()
        arrays = {}
        for name, p in self.run.splats.items():
            arrays[name] = p.detach().cpu()[frozen]
            for k, v in self.run.optimizers[name].state[p].items():
                arrays[f"{name}/{k}"] = v.cpu() if k == "step" else v.cpu()[frozen]
        return tensor_sha(arrays)


def projection(run, index):
    image, view, intrinsics, _ = run.views[index]
    h, w = image.shape[1:3]
    p = run.splats
    opacity = p["opacities"].sigmoid()
    batch, camera, ids, _, r, xy, z, conic, _ = fully_fused_projection(
        p["means"], None, p["quats"], p["scales"].exp(), view, intrinsics, w, h,
        packed=True, opacities=opacity)
    return batch, camera, ids, r, xy, z, conic, opacity


@torch.no_grad()
def bounds(xy, r, active, h, w):
    xy, r = xy[active], r[active]
    if not len(xy):
        return None
    lo = ((xy - r).amin(0) - 10).floor()
    hi = ((xy + r).amax(0) + 11).ceil()
    x0, y0, x1, y1 = torch.cat((lo, hi)).tolist()
    return (max(0, int(x0) // 16 * 16), max(0, int(y0) // 16 * 16),
            min(w, math.ceil(x1 / 16) * 16), min(h, math.ceil(y1 / 16) * 16))


def patch_render(run, index, local):
    image, view, _, _ = run.views[index]
    h, w = image.shape[1:3]
    b, c, ids, r, xy, depth, conic, opacity = projection(run, index)
    rect = bounds(xy, r, local.active[ids.long()], h, w)
    if rect is None:
        return None, None
    x, y, x1, y1 = rect
    # Keep the original camera projection, including the frustum-edge covariance clamp.
    # A conservative box prefilter preserves occluders and background contributors.
    with torch.no_grad():
        valid = ((xy[:, 0] + r[:, 0] >= x) & (xy[:, 0] - r[:, 0] <= x1)
                 & (xy[:, 1] + r[:, 1] >= y) & (xy[:, 1] - r[:, 1] <= y1))
    ids, b, c = ids[valid], b[valid], c[valid]
    xy = xy[valid] - xy.new_tensor([x, y])
    conic, alpha = conic[valid], opacity[ids.long()]
    coeff = torch.cat([run.splats["sh0"][ids.long()], run.splats["shN"][ids.long()]], 1)
    color = (spherical_harmonics(run.sh(), run.splats["means"], view, coeff,
                                 batch_ids=b, camera_ids=c, gaussian_ids=ids) + .5).clamp_min(0)
    width, height = x1 - x, y1 - y
    tw, th = math.ceil(width / 16), math.ceil(height / 16)
    _, keys, contributors = isect_tiles(xy, r[valid], depth[valid], 16, tw, th, packed=True,
                                        n_images=1, image_ids=c, gaussian_ids=ids, conics=conic, opacities=alpha)
    offsets = isect_offset_encode(keys, 1, tw, th)
    rgb, _ = rasterize_to_pixels(xy, conic, color, alpha, width, height, 16, offsets, contributors, packed=True)
    return rgb, rect


def objective(run, index, rgb, rect):
    image, _, _, mask = run.views[index]
    h, w = image.shape[1:3]
    x, y, x1, y1 = rect
    gt = image[:, y:y1, x:x1].float() / 255
    if mask is None:
        pixels = h * w
    else:
        pixels = mask.sum()
        valid = mask[:, y:y1, x:x1, None]
        rgb, gt = rgb * valid, gt * valid
    l1 = (rgb - gt).abs().sum() / (3 * pixels)
    # Fused SSIM uses valid 11x11 windows. Every center influenced by an active
    # pixel is included, with five further pixels of rendering context.
    valid_windows = max(0, x1 - x - 10) * max(0, y1 - y - 10)
    if not valid_windows:
        return .8 * l1
    dssim = ssim_loss(rgb.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2))
    return torch.lerp(l1, dssim * (valid_windows / ((w - 10) * (h - 10))), .2)


def forward(run, index, local, level):
    if level == "L2":
        rgb, rect = patch_render(run, index, local)
    else:
        rgb, _, _ = run.render(index)
        rect = (0, 0, rgb.shape[2], rgb.shape[1])
    if rgb is None:
        return None, rect, None
    return rgb, rect, objective(run, index, rgb, rect)


@torch.no_grad()
def support_tiles(run, index, local):
    image = run.views[index][0]
    h, w = image.shape[1:3]
    _, c, ids, r, xy, z, conic, opacity = projection(run, index)
    use = local.active[ids.long()]
    _, keys, _ = isect_tiles(xy[use], r[use], z[use], 16, math.ceil(w/16), math.ceil(h/16),
                            packed=True, n_images=1, image_ids=c[use], gaussian_ids=ids[use],
                            conics=conic[use], opacities=opacity[ids[use].long()])
    return torch.unique(keys >> 32).tolist()


def audit(run, index, local):
    gradients, images = {}, {}
    for level in ("L1", "L2"):
        rgb, rect, loss = forward(run, index, local, level)
        if loss is None:
            return {"visible": False}
        loss.backward()
        gradients[level] = {}
        for name, p in run.splats.items():
            gradients[level][name] = p.grad[local.rows].detach().clone()
            p.grad = None
        images[level] = rgb.detach()
    x, y, x1, y1 = rect
    rgb_error = (images["L1"][:, y:y1, x:x1] - images["L2"]).abs().max().item()
    errors = {}
    for name, reference in gradients["L1"].items():
        error = (gradients["L2"][name] - reference).norm().item()
        norm = reference.norm().item()
        errors[name] = {"error_l2": error, "reference_l2": norm, "pass": error <= max(1e-7, .01 * norm)}
    return {"visible": True, "camera": index, "rect": rect, "tiles": support_tiles(run, index, local),
            "rgb_max": rgb_error, "gradients": errors,
            "pass": rgb_error <= 2e-4 and all(e["pass"] for e in errors.values())}
