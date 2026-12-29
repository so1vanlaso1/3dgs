"""B01. Expected-depth TSDF in one normalized frame. No ground-truth geometry."""

import itertools
import os
import subprocess
from statistics import mean

import numpy as np
import open3d as od
import torch
from core import CACHE, HERE, directory, key, load, need, read, sha, write
from internal import apply_model, init, sync
from PIL import Image
from scoring import rgb8

RAYS = {
    "room": (0.38, 0.765, "coffee table"),
    "kitchen": (0.57, 0.39, "toy bulldozer"),
    "bonsai": (0.60, 0.49, "planter"),
}


def topology(mesh):
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    need(len(f) > 0 and np.isfinite(v).all(), "invalid mesh")
    _, sizes, _ = mesh.cluster_connected_triangles()
    edges = np.sort(np.concatenate([f[:, [i, (i + 1) % 3]] for i in range(3)]), axis=1)
    _, n = np.unique(edges, axis=0, return_counts=True)
    areas = (
        np.linalg.norm(
            np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1
        )
        / 2
    )
    return {
        "vertices": len(v),
        "triangles": len(f),
        "components": len(sizes),
        "largest": int(max(sizes)),
        "area": float(areas.sum()),
        "degenerate": int((areas < 1e-15).sum()),
        "boundary": int((n == 1).sum()),
        "nonmanifold": int((n > 2).sum()),
    }


def clean(mesh, voxel):
    def dedup(m):
        m.remove_duplicated_vertices()
        m.remove_degenerate_triangles()
        f = np.sort(np.asarray(m.triangles), axis=1)
        mask = np.ones(len(f), bool)
        mask[np.unique(f, axis=0, return_index=True)[1]] = False
        m.remove_triangles_by_mask(mask)
        m.remove_unreferenced_vertices()

    import copy

    m = copy.deepcopy(mesh)
    dedup(m)
    l, n, a = map(np.asarray, m.cluster_connected_triangles())
    m.remove_triangles_by_mask(((n < 8) & (a < 0.25 * voxel**2))[l])
    m.remove_unreferenced_vertices()
    m = m.simplify_quadric_decimation(
        round(len(m.triangles) * 0.65), boundary_weight=8.0
    )
    dedup(m)
    # Avoid leaving partially reoriented faces on non-orientable meshes.
    tmp = copy.deepcopy(m)
    oriented = tmp.orient_triangles()
    if oriented:
        m = tmp
    return m.compute_vertex_normals(), oriented


def scene(mesh):
    obj = od.t.geometry.RaycastingScene()
    obj.add_triangles(od.t.geometry.TriangleMesh.from_legacy(mesh))
    return obj


def cast(obj, K, c, h, w):
    rays = obj.create_rays_pinhole(K, np.linalg.inv(c), w, h)
    return obj.cast_rays(rays)


def panel(obj, K, c, h, w):
    res = cast(obj, K, c, h, w)
    normals = res["primitive_normals"].numpy()
    rgb = (np.abs(normals @ np.array([0.38, 0.52, 0.76]))[..., None] * 0.77 + 0.19) * [
        201,
        225,
        245,
    ]
    rgb[~np.isfinite(res["t_hit"].numpy())] = [14, 25, 39]
    return rgb.astype(np.uint8), res


def dump(p, name, img):
    Image.fromarray(img).save(p / (name + ".png"))


def edit(p, s, mesh, K, c, h, w, scale):
    x, y, label = RAYS[s]
    cam = scene(mesh)
    img, res = panel(cam, K, c, h, w)
    d = res["t_hit"].numpy()
    u, v = int(x * w), int(y * h)
    # The same first-camera ray in every arm. A bounded fallback retains misses.
    yy, xx = np.nonzero(np.isfinite(d) & (d > 0))
    j = np.argmin((xx - u) ** 2 + (yy - v) ** 2)
    err = float(np.hypot(xx[j] - u, yy[j] - v))
    if err > 0.025 * w:
        return {"passed": False, "reason": "no nearby ray hit", "offset_px": err}
    u, v = int(xx[j]), int(yy[j])
    anchor = c[:3, :3] @ (np.linalg.inv(K) @ [u + 0.5, v + 0.5, 1]) * d[v, u] + c[:3, 3]
    plan = {
        "region": label,
        "ray": [x, y],
        "actual_pixel": [u, v],
        "anchor": anchor.tolist(),
        "offset_px": err,
        "radius": 0.052 * scale,
        "delta": (-0.016 * scale * c[:3, 1]).tolist(),
        "tolerance": 2e-6 * scale,
    }
    write(p / "edit.json", plan)
    points = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.triangles, dtype=np.int32)
    np.savez(p / "surface.npz", points=points, faces=faces)
    dump(p, "before", img)
    for mode in ("create", "reopen"):
        cmd = [
            read(CACHE / "blender.path").strip(),
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "7",
            "-P",
            str(HERE / "edit.py"),
            "--",
            mode,
            str(p),
        ]
        subprocess.run(
            cmd,
            check=True,
            env={
                k: v
                for k, v in os.environ.items()
                if k not in ("PYTHONPATH", "PYTHONHOME")
            },
        )
        mesh.vertices = od.utility.Vector3dVector(
            np.load(p / (mode + ".npy")).astype(float)
        )
        dump(p, mode, panel(scene(mesh), K, c, h, w)[0])
    created, reopened = [load(p / (m + ".json")) for m in ("create", "reopen")]
    ok = (
        created["passed"]
        and reopened["passed"]
        and created["indices"] == reopened["indices"]
        and created["topology_sha256"] == reopened["topology_sha256"]
    )
    return {
        "passed": ok,
        "modified": reopened["modified"],
        "outside": reopened["outside"],
        "selection": len(created["indices"]),
        "version": reopened["version"],
        "max_error": reopened["max_error"],
        "offset_px": err,
    }


def consistency(a, b):
    d, K, c = a
    z, L, e = b
    y, x = np.nonzero(d > 0)
    xyz = (np.linalg.inv(e) @ c)[:3]
    uv = L @ (
        xyz[:, :3]
        @ (np.linalg.inv(K) @ np.stack([x + 0.5, y + 0.5, np.ones(len(x))]) * d[y, x])
        + xyz[:, 3:]
    )
    ok = uv[2] > 0
    uv = uv[:, ok]
    i, j = np.floor(uv[:2] / uv[2]).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < z.shape[1]) & (j < z.shape[0])
    target = z[j[ok], i[ok]]
    return np.abs(target - uv[2, ok])[target > 0]


@torch.no_grad()
def extract(p, s, r, near, external):
    p.mkdir()
    start = sync()
    lo, hi = np.percentile(r.parser.points, [1, 99], axis=0)
    length = float(np.max(hi - lo) * 1.2)
    scale = float(r.scene_scale)
    res = min(192, int(np.ceil(length / (0.01 * scale))))
    need(res >= 16, "TSDF resolution")
    voxel = length / res
    origin = (lo + hi - length) / 2
    integ = od.pipelines.integration
    volume = integ.UniformTSDFVolume(
        length=length,
        resolution=res,
        sdf_trunc=4 * voxel,
        origin=origin,
        color_type=integ.TSDFVolumeColorType.RGB8,
    )
    ids = np.linspace(0, len(r.trainset) - 1, min(64, len(r.trainset))).astype(int)
    T = np.asarray(r.parser.transform)
    factor = np.linalg.norm(T[:3, 0]) if external else 1.0
    if external:
        need(
            np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3) * factor**2, atol=1e-6)
            and np.linalg.det(T[:3, :3]) > 0,
            "non-similarity",
        )
    samples = []
    names = []

    def render(x, div):
        h0, w0 = x["image"].shape[:2]
        h, w = h0 // div, w0 // div
        K = x["K"].numpy().copy()
        K[0] *= w / w0
        K[1] *= h / h0
        c = x["camtoworld"].numpy()
        raw = c.copy()
        if external:
            raw = np.linalg.inv(T) @ c
            raw[:3, :3] *= factor
        out, alpha, _ = r.stage.render(
            r.scene.id,
            camtoworlds=torch.tensor(raw, dtype=torch.float32, device=r.device)[None],
            Ks=torch.from_numpy(K).cuda()[None],
            width=w,
            height=h,
            sh_degree=3,
            near_plane=float(near / factor),
            far_plane=1e10,
            render_mode="RGB+ED",
        )
        depth = out[0, :, :, 3].cpu().numpy() * np.float32(factor)
        depth[
            ~(
                (alpha[0, :, :, 0].cpu().numpy() > 0.7)
                & np.isfinite(depth)
                & (depth > 0)
                & (depth < 8 * scale)
            )
        ] = 0
        return rgb8(out[0, :, :, :3]), depth, K, c

    for idx in ids:
        x = r.trainset[int(idx)]
        rgb, d, K, c = render(x, 4)
        names.append(r.parser.image_names[r.trainset.indices[idx]])
        h, w = d.shape
        rgbd = od.geometry.RGBDImage.create_from_color_and_depth(
            od.geometry.Image(np.ascontiguousarray(rgb)),
            od.geometry.Image(np.ascontiguousarray(d)),
            depth_scale=1,
            depth_trunc=8 * scale,
            convert_rgb_to_intensity=False,
        )
        intr = od.camera.PinholeCameraIntrinsic(
            w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        )
        volume.integrate(rgbd, intr, np.linalg.inv(c))
        samples.append((d, K, c))
    mesh = volume.extract_triangle_mesh().compute_vertex_normals()
    sec = sync() - start
    need(len(mesh.triangles) > 0, "empty TSDF")
    start = sync()
    cleaned, oriented = clean(mesh, voxel)
    cleanup = sync() - start
    write(
        p / "cameras.json",
        {
            "names": names,
            "origin": origin.tolist(),
            "length": length,
            "transform": T.tolist(),
            "scene_scale": scale,
            "raw_to_scene_scale": factor,
            "depth_trunc": 8 * scale,
            "alpha": 0.7,
            "downsample": 4,
            "intrinsics": [k.tolist() for _, k, _ in samples],
            "poses": [c.tolist() for _, _, c in samples],
        },
    )
    np.savez_compressed(p / "depths.npz", *[x[0] for x in samples])
    err = np.concatenate([consistency(a, b) for a, b in itertools.pairwise(samples)])
    metrics = {
        "near": near,
        "grid": res,
        "voxel": voxel,
        "truncation": 4 * voxel,
        "extraction_s": sec,
        "cleanup_s": cleanup,
        "oriented": oriented,
        "cameras": key(names),
        "valid": mean(float((d > 0).mean()) for d, _, _ in samples),
        "cross_view_median": float(np.median(err)) if len(err) else None,
        "cross_view_count": len(err),
    }
    ref = r.valset[0]
    rgb, d, K, c = render(ref, 2)
    h, w = d.shape
    dump(
        p,
        "reference",
        np.asarray(Image.fromarray(ref["image"].byte().numpy()).resize((w, h))),
    )
    dump(p, "prediction", rgb)
    dump(p, "depth", np.uint8(255 * np.minimum(1, d / (4 * scale))))
    for name, model in (("raw", mesh), ("clean", cleaned)):
        path = p / (name + ".ply")
        need(od.io.write_triangle_mesh(str(path), model), path)
        obj = scene(model)
        hits = []
        deviations = []
        for z, k, cam in samples:
            l = cast(obj, k, cam, *z.shape)["t_hit"].numpy()
            both = np.isfinite(l) & (l > 0) & (z > 0)
            hits.append(float(both.sum() / max(1, (z > 0).sum())))
            deviations.append(np.abs(z[both] - l[both]))
        dev = np.concatenate(deviations)
        info = dict(
            **topology(model),
            bytes=path.stat().st_size,
            hit=mean(hits),
            self_median=float(np.median(dev)) if len(dev) else None,
        )
        metrics.update({name + "_" + k: v for k, v in info.items()})
        img, res = panel(obj, K, c, h, w)
        dump(p, name, img)
        if name == "clean":
            uv = res["primitive_uvs"].numpy()
            img[
                (np.minimum(np.min(uv, axis=2), 1 - uv.sum(axis=2)) < 0.045)
                & np.isfinite(res["t_hit"].numpy())
            ] = [16, 40, 60]
            dump(p, "wire", img)
    try:
        result = edit(p, s, cleaned, K, c, h, w, scale)
    except Exception as exc:  # noqa: BLE001 - preserve extraction when Blender fails
        import traceback

        traceback.print_exc()
        result = {"passed": False, "reason": str(exc)}
    write(p / "verification.json", result)
    metrics.update({"edit_" + k: v for k, v in result.items()})
    write(p / "extraction.json", metrics)
    return metrics


def run(job, p):
    r, ident = init(job, p)
    try:
        m = job["method"]
        parent = directory(job["deps"][0]) / "fit"
        detail = load(parent / "fit.json")
        state = detail["states"][-1]
        f = parent / state["file"]
        need(state["checkpoint"] == sha(f), "model")
        external = m == "Graphdeco"
        near = apply_model(r, f, state["updates"])
        if external:
            near *= float(np.linalg.norm(r.parser.transform[:3, 0]))
        else:
            for k in ("scene_scale", "transform", "initial", "order"):
                need(detail["identity"][k] == ident[k], k)
            if m == "DRGS":
                from scoring import conditions

                near = list(conditions(job, detail))[-1][2]
        allrows = []
        for label, val in [("matched", 0.01), ("deployed", near)]:
            if label == "deployed" and near == 0.01:
                metrics = allrows[0]
            else:
                metrics = extract(p / label, job["scene"], r, val, external)
            allrows.append(
                dict(
                    metrics,
                    condition=label,
                    folder="matched" if val == 0.01 else label,
                    checkpoint=state["checkpoint"],
                )
            )
        write(p / "mesh.json", allrows)
    finally:
        r.writer.close()
