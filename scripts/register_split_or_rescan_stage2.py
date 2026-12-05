"""Stage 2 RGB-only localization for the frozen Split or Rescan booth pilot."""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from iphone_rescan_alignment import NativeFrames, rgb_depth


STAGE1 = Path("results/split_or_rescan/stage1_20261130")
OUTPUT = STAGE1.with_name("stage2_20261130")
SOURCE = Path("results/iphone_rescan_v2/raw/e1cfcfffe4")
SECONDARY = STAGE1.with_name("archive_revisit_20261130")
SIZE = (1920, 1440)
FIT_SCALE = .5
ANCHOR = 10818
# The previously inspected close-up, a wider board view, and a separate revisit.
# All are frozen Newscan development images and never enter the landmark map.
DEVELOPMENT = [2277, 10862, 13022]
SIFT_LIMIT = 2000


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def camera(record):
    intrinsics = record["intrinsics_native_px"]
    fx, fy, cx, cy = (intrinsics[key] for key in ("fx", "fy", "cx", "cy"))
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)


def view(record):
    pose = record["recorded_pose"]
    rotation = Rotation.from_quat(pose["quaternion_xyzw"]).as_matrix().T
    translation = -rotation @ np.array(pose["position_m"], dtype=float)
    return np.column_stack((rotation, translation))


def resize_pixels(pixels, scale):
    return (pixels + .5) * scale - .5


def project(xyz, pose, k):
    camera_xyz = xyz @ pose[:, :3].T + pose[:, 3]
    image = camera_xyz @ k.T
    return image[:, :2] / image[:, 2:3], camera_xyz[:, 2]


def backproject(pixels, z, pose, k):
    rays = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(k).T
    return (rays * np.broadcast_to(z, len(pixels))[:, None] - pose[:, 3]) @ pose[:, :3]


def on_plane(pixels, pose, k, center, normal):
    origin = -pose[:, 3] @ pose[:, :3]
    rays = backproject(pixels, 1., pose, k) - origin
    return origin + rays * ((center - origin) @ normal / (rays @ normal))[:, None]


def transform(points, h):
    return cv2.perspectiveTransform(np.asarray(points, dtype=float)[None], h)[0]


def gray_rgb(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def small(gray):
    return cv2.resize(gray, (960, 720), interpolation=cv2.INTER_AREA)


def sift(sift_detector, gray):
    keys, descriptors = sift_detector.detectAndCompute(small(gray), None)
    return resize_pixels(np.array([key.pt for key in keys]), 1 / FIT_SCALE), descriptors


def build_map(fit, images, out):
    cache = out / "initial_sift_map.npz"
    fingerprint = np.array([sha(STAGE1 / "initial_inputs.json"), str(SIFT_LIMIT),
                            cv2.__version__, hashlib.sha256("".join(inspect.getsource(fn) for fn in
                             (build_map, sift, small, backproject, resize_pixels, camera, view, rgb_depth))
                             .encode()).hexdigest()])
    if cache.exists():
        with np.load(cache) as saved:
            if np.array_equal(saved["fingerprint"], fingerprint):
                return saved["descriptors"], saved["xyz"], saved["frames"], saved["pixels"]
    detector = cv2.SIFT_create(nfeatures=SIFT_LIMIT)
    descriptors, xyz, frames, observations = [], [], [], []
    for i, record in enumerate(fit):
        frame = record["frame_id"]
        pixels, desc = sift(detector, gray_rgb(images[frame]))
        depth, confidence = rgb_depth(SOURCE, frame)
        # Calibrated depth centers follow the archive convention used by the
        # fusion and alignment scripts: native coordinate / 7.5.
        x, y = np.rint(pixels / 7.5).astype(int).T
        x = np.clip(x, 0, depth.shape[1] - 1)
        y = np.clip(y, 0, depth.shape[0] - 1)
        z = depth[y, x] * .001
        neighborhood = np.ones((3, 3), np.uint8)
        continuous = cv2.dilate(depth, neighborhood) - cv2.erode(depth, neighborhood)
        keep = ((confidence[y, x] == 2) & (z >= .25) & (z <= 5.)
                & (continuous[y, x] <= 45))
        descriptors.append(desc[keep])
        xyz.append(backproject(pixels[keep], z[keep], view(record), camera(record)))
        frames.append(np.full(keep.sum(), frame))
        observations.append(pixels[keep])
        if (i + 1) % 50 == 0:
            print(f"Map features: {i + 1}/{len(fit)} initial fit views", flush=True)
    result = tuple(np.concatenate(parts) for parts in (descriptors, xyz, frames, observations))
    temporary = cache.with_suffix(".partial.npz")
    np.savez(temporary, fingerprint=fingerprint, descriptors=result[0], xyz=result[1],
             frames=result[2], pixels=result[3])
    os.replace(temporary, cache)
    return result


def stats(delta):
    if len(delta) == 0:
        return None
    norms = np.linalg.norm(delta, axis=1)
    return {"count": len(delta), "median": float(np.median(norms)),
            "p90": float(np.percentile(norms, 90)),
            "signed_xy": np.median(delta, axis=0).tolist()}


def pnp(xyz, pixels, k, radius=6.0):
    if len(xyz) < 8:
        return None, np.array([], dtype=int)
    cv2.setRNGSeed(17)
    ok, r, t, inliers = cv2.solvePnPRansac(xyz, pixels, k, None, iterationsCount=3500,
                                          reprojectionError=radius, confidence=.9999,
                                          flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None or len(inliers) < 8:
        return None, np.array([], dtype=int)
    inliers = inliers.ravel()
    r, t = cv2.solvePnPRefineLM(xyz[inliers], pixels[inliers], k, None, r, t)
    return np.column_stack((cv2.Rodrigues(r)[0], t)), inliers


def global_pose(gray, k, mapping, fit_by_id, reference_query):
    desc, xyz, frames, initial_pixels = mapping
    pixels, query_desc = sift(cv2.SIFT_create(nfeatures=5000), gray)
    if reference_query:
        # Broad background control defined in the displayed frame. Exclude the
        # upper-left English panel and a descriptor margin without using the
        # reference line coordinates or the transcription.
        x, y = pixels.T
        keep = ~((SIZE[1] - 1 - y < .45 * SIZE[1] + 48.) &
                 (x < .48 * SIZE[0] + 48.))
        pixels, query_desc = pixels[keep], query_desc[keep]
    cv2.setRNGSeed(17)
    index = cv2.flann_Index(query_desc, {"algorithm": 1, "trees": 4})
    ii, dd = index.knnSearch(desc, 2, params={"checks": 24})
    ratio2 = dd[:, 0] / np.maximum(dd[:, 1], 1e-8)
    use = np.flatnonzero(ratio2 < .72 ** 2)
    lookup = {}
    for landmark in use:
        lookup.setdefault(ii[landmark, 0], []).append(landmark)
    groups = []
    for key, landmarks in sorted(lookup.items()):
        ordered = np.array(landmarks)[np.argsort(ratio2[landmarks])]
        base = ordered[0]
        agree = ordered[np.linalg.norm(xyz[ordered] - xyz[base], axis=1) <= .065]
        groups.append((key, base, agree))
    matches = []
    repeated_residuals = []
    for key, base, agree in groups:
        other = agree[frames[agree] != frames[base]]
        nearest = None
        if len(other):
            nearest = int(other[0])
            frame = fit_by_id[frames[nearest]]
            uv, z = project(xyz[base:base + 1], view(frame), camera(frame))
            if z[0] > 0:
                repeated_residuals.append(float(np.linalg.norm(uv[0] - initial_pixels[nearest])))
        matches.append((key, base, nearest))
    if not matches:
        return None, {"unique_matches": 0}, None
    keys, bases = map(np.array, zip(*[(key, base) for key, base, _ in matches]))
    support = np.array([other is not None for _, _, other in matches])
    # Reserve every fifth query keypoint before selecting PnP inliers.
    check = keys % 5 == 0
    fit = np.flatnonzero(~check & support)
    if len(fit) < 30:
        fit = np.flatnonzero(~check)
    pose, inliers = pnp(xyz[bases[fit]], pixels[keys[fit]], k)
    summary = {"reference_sift_panel_excluded": reference_query, "unique_matches": len(keys), "repeated_landmarks_within_65mm": int(support.sum()),
               "repeat_initial_reprojection_px": (None if not repeated_residuals else
                   {"median": float(np.median(repeated_residuals)),
                    "p90": float(np.percentile(repeated_residuals, 90))}),
               "pnp_input_matches": len(fit), "pnp_inliers": len(inliers),
               "pnp_uses_repeated_only": len(fit) > 0 and bool(support[fit].all()),
               "pnp_inlier_ratio": len(inliers) / max(len(fit), 1)}
    raw = {"world": xyz[bases], "observed": pixels[keys], "check": check, "repeated": support,
           "source_frames": frames[bases], "source_pixels": initial_pixels[bases],
           "repeat_frames": np.array([frames[other] if other is not None else -1
                                      for _, _, other in matches])}
    if pose is not None:
        projected, depth = project(xyz[bases], pose, k)
        selected = fit[inliers]
        raw.update(projected=projected, inlier=np.isin(np.arange(len(keys)), selected))
        summary.update(pnp_inlier_span_native_px=np.ptp(pixels[keys[selected]], axis=0).tolist(),
                       pnp_positive_depth_fraction=float((depth[selected] > 0).mean()),
                       pnp_fit_native_px=stats(projected[selected] - pixels[keys[selected]]),
                       pnp_disjoint_repeated_native_px=stats(
                           (projected - pixels[keys])[check & support & (depth > 0)]))
    return pose, summary, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--map-only", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(6)
    initial = read(STAGE1 / "initial_inputs.json")
    fit = initial["fit_frames"]
    split = read(STAGE1 / "splits/frame_split.json")
    assert set(split["fit"]) == {row["frame_id"] for row in fit}
    assert set(split["fit"]).isdisjoint(split["heldout"])
    images = NativeFrames(STAGE1 / "dataset_audit", SIZE)
    mapping = build_map(fit, images, out)
    print(f"Map ready: {len(mapping[0]):,} landmarks from {len(set(mapping[2]))} initial fit frames",
          flush=True)
    if not args.map_only:
        register(out, initial, images, mapping, split)




def plane_warp(corners, source, k_source, target, k_target):
    a, _ = project(corners, source, k_source)
    b, _ = project(corners, target, k_target)
    return cv2.getPerspectiveTransform(a.astype(np.float32), b.astype(np.float32))


def pose_vector(pose):
    return np.r_[cv2.Rodrigues(pose[:, :3])[0].ravel(), pose[:, 3]]


def vector_pose(params):
    return np.column_stack((cv2.Rodrigues(params[:3])[0], params[3:]))


def local_fit(world, observed, k, seed):
    def residual(params):
        return (project(world, vector_pose(params), k)[0] - observed).ravel()
    result = least_squares(residual, pose_vector(seed), loss="soft_l1", f_scale=1.2,
                           max_nfev=100)
    return vector_pose(result.x)


def local_template(gray, board):
    polygon = np.asarray(board["anchor_polygon_native_px"], dtype=float)
    lower = np.floor(polygon.min(axis=0)).astype(int) - [120, 150]
    upper = np.ceil(polygon.max(axis=0)).astype(int) + [120, 150]
    x, y = lower
    width, height = upper - lower
    crop = gray[y:y + height, x:x + width]
    mask = np.zeros_like(crop)
    cv2.fillConvexPoly(mask, np.rint(polygon - lower).astype(np.int32), 255)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    features = cv2.goodFeaturesToTrack(crop, 950, .008, 4., mask=mask, blockSize=5)[:, 0]
    unit_quad = np.float32([[0, 0], [0, 1], [1, 1], [1, 0]])
    fraction = transform(features + lower,
                         cv2.getPerspectiveTransform(polygon.astype(np.float32), unit_quad))
    # Board-length coordinate. Keep all features in the lower middle bands
    # out of refinement. Alternate the remaining 8x4 cells as a second holdout.
    cells = np.floor(fraction * [8, 4]).astype(int)
    check = ((cells.sum(axis=1) % 2 == 0)
             | ((fraction[:, 0] >= .52) & (fraction[:, 0] <= .81)))
    return crop, (x, y, width, height), features, fraction, check


def local_tracks(gray, h, template):
    source, (x, y, width, height), features, _, _ = template
    origin = np.array([[1., 0., x], [0., 1., y], [0., 0., 1.]])
    warp = h @ origin
    projected = cv2.warpPerspective(gray, warp, (width, height),
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    footprint = cv2.warpPerspective(np.full(gray.shape, 255, np.uint8), warp, (width, height),
                                    flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    smooth = cv2.GaussianBlur(projected, (5, 5), .65)
    src = cv2.GaussianBlur(source, (5, 5), .45)
    src = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(src)
    dst = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(smooth)
    lk = dict(winSize=(19, 19), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, .01))
    moved, m_valid, _ = cv2.calcOpticalFlowPyrLK(src, dst, features[:, None], None, **lk)
    returned, r_valid, _ = cv2.calcOpticalFlowPyrLK(dst, src, moved, None, **lk)
    moved = moved[:, 0]
    fb = np.linalg.norm(returned[:, 0] - features, axis=1)
    p = np.rint(moved).astype(int)
    inner = cv2.erode(footprint, np.ones((17, 17), np.uint8))
    inside = inner[p[:, 1].clip(0, height - 1), p[:, 0].clip(0, width - 1)] > 0
    inside &= ((p[:, 0] >= 9) & (p[:, 0] < width - 9)
               & (p[:, 1] >= 9) & (p[:, 1] < height - 9))
    ncc = np.zeros(len(features))
    plausible = m_valid.ravel().astype(bool) & r_valid.ravel().astype(bool) & inside & (fb <= .60)
    for i in np.flatnonzero(plausible):
        a = cv2.getRectSubPix(src, (15, 15), tuple(features[i])).astype(float)
        b = cv2.getRectSubPix(dst, (15, 15), tuple(moved[i])).astype(float)
        a -= a.mean()
        b -= b.mean()
        ncc[i] = np.vdot(a, b) / max(1e-8, np.linalg.norm(a) * np.linalg.norm(b))
    keep = plausible & (ncc >= .68)
    return transform(moved, warp), keep, ncc, fb


def board_registration(gray, k, coarse, context):
    corners, normal, anchor_pose, anchor_k, template = context
    _, (x, y, _, _), features, fraction, check = template
    anchor_pixels = features + [x, y]
    world = on_plane(anchor_pixels, anchor_pose, anchor_k, corners[0], normal)
    h = plane_warp(corners, anchor_pose, anchor_k, coarse, k)
    observed, good, ncc, fb = local_tracks(gray, h, template)
    train = good & ~check
    # No held-out points enter either the RANSAC bootstrap or metric refinement.
    if train.sum() < 10:
        return coarse, {"fit_matches": int(train.sum()), "status": "too_few_reliable_local_matches"}, {}
    h2, inliers = cv2.findHomography(anchor_pixels[train], observed[train], cv2.RANSAC, 3.,
                                     maxIters=2500, confidence=.999)
    if h2 is None or int(inliers.sum()) < 9:
        return coarse, {"fit_matches": int(train.sum()), "status": "no_coherent_local_homography"}, {}
    inliers = inliers.ravel().astype(bool)
    first_h = h2
    # The held-out correspondences are measured from the original global
    # proposal, independently of the poster fit and without residual trimming.
    check_observed = observed.copy()
    check_good = good & check
    check_ncc = ncc.copy()
    check_fb = fb.copy()
    observed, good, ncc, fb = local_tracks(gray, first_h, template)
    train = good & ~check
    # Reject flow aliases using the train-only homography, then solve a rigid
    # calibrated camera rather than exporting an independent image warp.
    baseline = transform(anchor_pixels, first_h)
    train &= np.linalg.norm(observed - baseline, axis=1) <= 3.5
    if train.sum() < 10:
        return coarse, {"fit_matches": int(train.sum()), "status": "local_refit_failed"}, {}
    refined = local_fit(world[train], observed[train], k, coarse)
    predicted, z = project(world, refined, k)
    coarse_predicted, _ = project(world, coarse, k)
    local = check_good & (z > 0)
    raw = dict(world=world, anchor_uv=anchor_pixels, planned_check=check, fractions=fraction,
               fit_retained=train, observed_fit=observed, check_retained=local,
               observed_check=check_observed, positive_depth=z > 0, predicted=predicted,
               predicted_coarse=coarse_predicted, fit_ncc=ncc, check_ncc=check_ncc,
               fit_fb_anchor_px=fb, check_fb_anchor_px=check_fb)
    near = local & (fraction[:, 0] >= .52) & (fraction[:, 0] <= .81)
    support = fraction[local]
    result = {"status": "candidate", "fit_matches": int(train.sum()),
              "check_matches": int(local.sum()), "check_near_line_matches": int(near.sum()),
              "check_fraction_span": (np.ptp(support, axis=0).tolist() if len(support) else None),
              "fit_native_px": stats((predicted - observed)[train]),
              "withheld_global_estimate_native_px": stats((coarse_predicted - check_observed)[local]),
              "withheld_native_px": stats((predicted - check_observed)[local]),
              "withheld_near_line_native_px": stats((predicted - check_observed)[near]),
              "refinement_translation_m": float(np.linalg.norm(
                  -refined[:, 3] @ refined[:, :3] + coarse[:, 3] @ coarse[:, :3])),
              "refinement_rotation_deg": float(np.degrees(Rotation.from_matrix(
                  refined[:, :3] @ coarse[:, :3].T).magnitude()))}
    return refined, result, raw


def load_seed(out, label, gray, k, mapping, fit_by_id, source_digest, reference_query):
    path = out / "points" / f"{label}_global.npz"
    receipt = path.with_suffix(".json")
    fingerprint = hashlib.sha256((inspect.getsource(global_pose) + inspect.getsource(pnp)
                                  + source_digest + sha(out / "initial_sift_map.npz")
                                  + repr(k.tolist()) + repr(reference_query)).encode()).hexdigest()
    if receipt.is_file() and path.is_file():
        saved = read(receipt)
        if saved["fingerprint"] == fingerprint:
            return np.asarray(saved["pose"]) if saved["pose"] is not None else None, saved["metrics"]
    started = time.perf_counter()
    seed, summary, raw = global_pose(gray, k, mapping, fit_by_id, reference_query)
    summary["global_uncached_seconds"] = time.perf_counter() - started
    if raw:
        np.savez_compressed(path, **raw)
    write(receipt, {"fingerprint": fingerprint, "pose": seed.tolist() if seed is not None else None,
                    "metrics": summary})
    return seed, summary


def register(out, initial, images, mapping, split):
    (out / "points").mkdir(exist_ok=True)
    fit_by_id = {row["frame_id"]: row for row in initial["fit_frames"]}
    board = initial["board"]
    anchor = fit_by_id[board["anchor_frame_id"]]
    corners, normal = (np.asarray(board[name], dtype=float)
                       for name in ("plane_corners_world_m", "front_normal_world"))
    anchor_gray = gray_rgb(images[ANCHOR])
    context = (corners, normal, view(anchor), camera(anchor), local_template(anchor_gray, board))
    supplements = read(STAGE1 / "supplemental_inputs.json")["frames"]
    ledger = [json.loads(line) for line in
              (STAGE1 / "capture_manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    refs = [row for row in ledger
            if row["split"] == "development_reference" and row["frame_id"] == 3376]
    dev = [row for row in ledger if row["frame_id"] in DEVELOPMENT and
           row["split"] == "initial_development"]
    assert len(refs) == 1 and len(dev) == len(DEVELOPMENT)
    fit_controls = [row for row in initial["fit_frames"] if row["frame_id"] != ANCHOR
                    and (STAGE1 / "masks/initial" / f'{row["frame_id"]:06}.png').is_file()]
    rows = []
    for record in fit_controls + dev + supplements + refs:
        started = time.perf_counter()
        frame, role = record["frame_id"], record["split"]
        label = ("newscan" if role.startswith("initial_") else "secondary") + f"_{frame:06}"
        if role.startswith("initial_"):
            rgb = images[frame]
            digest = hashlib.sha256(rgb).hexdigest()
            if digest != record["rgb_sha256"]:
                raise ValueError(f"Initial control RGB changed: {frame}")
            gray = gray_rgb(rgb)
        else:
            path = Path(record["image_path"])
            digest = sha(path)
            if digest != record["image_file_sha256"]:
                raise ValueError(f"Secondary image changed: {path}")
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        assert gray.shape == SIZE[::-1]
        k = camera(record)
        if role == "initial_fit":
            seed, summary = view(record), {"method": "recorded-pose consistency control"}
        else:
            seed, summary = load_seed(out, label, gray, k, mapping, fit_by_id, digest,
                                      role == "development_reference")
        known = view(record) if role.startswith("initial_") else None
        result = {"frame_id": frame, "label": label, "role": role, "global": summary,
                  "intrinsics_cv_native_px": k.tolist(), "global_world_to_camera": None,
                  "local_world_to_camera": None, "known_world_to_camera": None if known is None else known.tolist()}
        if seed is not None:
            local_started = time.perf_counter()
            refined, local, raw = board_registration(gray, k, seed, context)
            local["refinement_seconds"] = time.perf_counter() - local_started
            result.update(local=local, global_world_to_camera=seed.tolist(),
                          local_world_to_camera=refined.tolist())
            if raw:
                np.savez_compressed(out / "points" / f"{label}_board.npz", **raw)
        result["processing_seconds_with_cache"] = time.perf_counter() - started
        print(f"{label} {role}  global {summary.get('pnp_inliers')}  local {result.get('local')}", flush=True)
        rows.append(result)
        write(out / "registration.json", rows)


if __name__ == "__main__":
    main()
