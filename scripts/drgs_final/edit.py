"""Blender background script. Run create and reopen in separate processes."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def selection(x, faces, center, radius):
    d = np.linalg.norm(x - center, axis=1)
    inside = d < radius
    local = faces[inside[faces].any(axis=1)]
    adj = {}
    for f in local:
        for i in f:
            if inside[i]:
                adj.setdefault(i, set()).update(j for j in f if inside[j])
    if not adj:
        raise ValueError("empty selection")
    q = [min(adj, key=lambda i: (d[i], i))]
    connected = set(q)
    for i in q:
        for j in adj[i] - connected:
            connected.add(j)
            q.append(j)
    if len(q) < 8:
        raise ValueError("fewer than eight connected vertices")
    ids = np.array(sorted(q))
    w = 0.5 + 0.5 * np.cos(np.pi * d[ids] / radius)
    return ids, w / w.max()


def compare(before, faces, pred, actual, tri, ids, tol):
    if actual.shape != before.shape or not np.array_equal(tri, faces):
        raise ValueError("topology changed")
    error = np.linalg.norm(actual - pred, axis=1)
    dist = np.linalg.norm(actual - before, axis=1)
    mask = np.ones(len(actual), bool)
    mask[ids] = False
    if not mask.any():
        raise ValueError("nonlocal selection")
    ok = bool(
        np.isfinite(actual).all()
        and error.max() <= tol
        and dist[mask].max() <= tol
        and dist.max() > tol
    )
    return {
        "passed": ok,
        "modified": int((dist > tol).sum()),
        "outside": int((dist[mask] > tol).sum()),
        "max_outside": float(dist[mask].max()),
        "max_error": float(error.max()),
        "max_displacement": float(dist.max()),
        "vertices": len(actual),
        "triangles": len(tri),
        "topology_preserved": True,
    }


def main():
    import bpy

    mode, folder = sys.argv[-2:]
    p = Path(folder)
    plan = json.loads((p / "edit.json").read_text())
    data = np.load(p / "surface.npz")
    x, faces = data["points"], data["faces"]
    ids, w = selection(x, faces, np.array(plan["anchor"]), plan["radius"])
    pred = x.copy()
    pred[ids] += w[:, None] * np.asarray(plan["delta"])
    blend = str(p / "edited.blend")
    if mode == "create":
        bpy.ops.wm.read_factory_settings(use_empty=True)
        mesh = bpy.data.meshes.new("Clean polygon surface")
        mesh.from_pydata(x.tolist(), [], faces.tolist())
        mesh.update()
        obj = bpy.data.objects.new("Localized edit", mesh)
        bpy.context.collection.objects.link(obj)
        obj.vertex_groups.new(name="Connected patch").add(ids.tolist(), 1.0, "REPLACE")
        obj.data.vertices.foreach_set("co", pred.ravel())
        obj.data.update()
        bpy.ops.wm.save_as_mainfile(filepath=blend)
    else:
        bpy.ops.wm.open_mainfile(filepath=blend)
        obj = bpy.data.objects["Localized edit"]
    mesh = obj.data
    actual = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get("co", actual.ravel())
    tri = np.empty((len(mesh.loops),), np.int32)
    mesh.loops.foreach_get("vertex_index", tri)
    tri = tri.reshape(-1, 3)
    check = compare(x, faces, pred, actual, tri, ids, plan["tolerance"])
    group = [v.index for v in mesh.vertices if len(v.groups)]
    check.update(
        version=bpy.app.version_string,
        indices=ids.tolist(),
        connected=True,
        transform=np.asarray(obj.matrix_world).tolist(),
        topology_sha256=hashlib.sha256(tri.tobytes()).hexdigest(),
    )
    check["passed"] &= bool(
        group == ids.tolist()
        and np.allclose(check["transform"], np.eye(4), rtol=0, atol=1e-7)
    )
    np.save(p / (mode + ".npy"), actual)
    (p / (mode + ".json")).write_text(json.dumps(check, indent=2))


if __name__ == "__main__":
    main()
