"""Freeze the retrospective booth pilot inputs before supplemental registration."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from iphone_rescan_alignment import NativeFrames, rgb_depth
from stray_scanner_reconstruct import columns, read_csv


OUT = Path("results/split_or_rescan/stage1_20261130")
ARCHIVE = Path("results/iphone_rescan_v2")
SOURCE = ARCHIVE / "raw/e1cfcfffe4"
SECONDARY = OUT.parent / "archive_revisit_20261130"
SIZE = (1920, 1440)
ANCHOR = 10818
MIN_RANGE_M = 2.15
TEMPORAL_BIN_S = .35
NEAR_METRES, NEAR_DEGREES = .13, 9
MAX_THUMBNAIL_RMSE = .035
BOARD = ["booth", "english_poster", "poster_line_01"]

# Interior of the English panel body in the initial anchor alone (upright half-scale).
ANCHOR_UPRIGHT = [[107, 201], [166, 204], [168, 332], [105, 333]]

# Independently drawn source line quads (clockwise upright, native scale).
REFERENCE_QUADS = {
    3248: [[111, 340], [266, 343], [267, 360], [113, 358]],
    3296: [[43, 344], [261, 340], [262, 363], [46, 366]],
    3376: [[192, 430], [516, 418], [518, 445], [197, 458]],
    3440: [[469, 508], [714, 458], [721, 483], [472, 535]],
}
ANSWER = "story. History is no longer a"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def native(upright):
    x, y = np.asarray(upright, dtype=np.float64).T
    return np.column_stack((y, SIZE[1] - 1 - x))


def raster(polygon, size=SIZE):
    mask = np.zeros(size[::-1], np.uint8)
    cv2.fillConvexPoly(mask, np.int32(np.rint(polygon * 16)), 255, shift=4)
    return mask


def save_png(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise OSError(f"Could not save {path}")


def camera(rows, frame):
    row = rows[frame]
    if int(row["frame"]) != frame:
        raise ValueError(f"Odometry row does not match frame {frame}")
    return {
        "intrinsics_native_px": {key: float(row[key]) for key in ("fx", "fy", "cx", "cy")},
        "distortion": {"coefficients": None, "distortion_center": [row["distortion_center_x"].strip() or None,
                                                                     row["distortion_center_y"].strip() or None],
                       "status": "not supplied in this capture; lens calibration pending"},
        "recorded_pose": {"position_m": [float(row[key]) for key in ("x", "y", "z")],
                          "quaternion_xyzw": [float(row[key]) for key in ("qx", "qy", "qz", "qw")],
                          "convention": "native +x right, +y down, +z forward, camera-to-capture-world"},
    }


def record(capture, pass_id, frame, split, path, digest, timings):
    return dict(zip(("room_id", "artifact_id", "detail_id"), BOARD), capture_id=capture,
                pass_id=pass_id, frame_id=frame, split=split, image_path=path, rgb_sha256=digest,
                width=SIZE[0], height=SIZE[1], device="iPhone, Stray Scanner; model and lens unverified",
                capture_seconds=timings)


def anchor_board(position, rotation, intrinsics):
    polygon = native(2 * np.array(ANCHOR_UPRIGHT))
    depth, conf = rgb_depth(SOURCE, ANCHOR)
    valid = (raster(polygon / 7.5, (256, 192)) > 0) & (conf == 2) & (depth >= 250) & (depth <= 5000)
    y, x = np.where(valid)
    z = depth[y, x] * .001
    fx, fy, cx, cy = intrinsics[ANCHOR]
    points = np.column_stack(((7.5 * x - cx) * z / fx, (7.5 * y - cy) * z / fy, z))
    keep = abs(z - np.median(z)) < .12
    for _ in range(3):
        if keep.sum() < 50:
            raise ValueError("Insufficient confidence-2 planar LiDAR samples inside the anchor panel")
        center = points[keep].mean(axis=0)
        normal = np.linalg.svd(points[keep] - center, full_matrices=False)[2][-1]
        normal *= -1 if normal[2] > 0 else 1
        residual = (points - center) @ normal
        keep = abs(residual) <= .040
    rays = np.column_stack(((polygon[:, 0] - cx) / fx, (polygon[:, 1] - cy) / fy, np.ones(4)))
    corners = rays * ((center @ normal) / (rays @ normal))[:, None]
    to_world = rotation[ANCHOR].T
    return dict(anchor_frame_id=ANCHOR, anchor_polygon_native_px=polygon.tolist(),
                plane_corners_world_m=(corners @ to_world + position[ANCHOR]).tolist(),
                front_normal_world=(normal @ to_world).tolist(),
                plane_median_abs_residual_mm=round(1000 * float(np.median(abs(residual[keep]))), 3),
                fit_depth_samples=int(keep.sum()))


def thumbnail(rgb):
    return cv2.cvtColor(cv2.resize(rgb, (32, 24), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)


def rmse_to(thumb, other):
    difference = (other - thumb.astype(np.float32)) / 255
    return np.sqrt(np.mean(difference ** 2, axis=(1, 2)))


def possible_target_visibility(corners, normal, position, rotation, intrinsics):
    # Pad the board panel and the image bounds so uncertain partial views stay excluded.
    center = corners.mean(axis=0)
    guarded = center + 1.6 * (corners - center)
    eye = np.einsum("nki,nij->nkj", guarded[None] - position[:, None], rotation)
    x, y, z = eye.transpose(2, 0, 1)
    fx, fy, cx, cy = intrinsics.T[:, :, None]
    u = fx * x + cx * z
    v = fy * y + cy * z
    return ((position - center) @ normal >= -.08) & (z > 0).any(axis=1) & (
        (u >= -100 * z).any(axis=1) & (u <= (SIZE[0] + 100) * z).any(axis=1)
        & (v >= -100 * z).any(axis=1) & (v <= (SIZE[1] + 100) * z).any(axis=1)
    )


def target_support(frame, images, position, rotation, intrinsics, corners, normal):
    fx, fy, cx, cy = intrinsics[frame]
    eye = (corners - position[frame]) @ rotation[frame]
    ray = position[frame] - corners.mean(axis=0)
    facing = normal @ ray / np.linalg.norm(ray)
    if eye[:, 2].min() <= 0 or facing < .30:
        return {}, None
    polygon = eye[:, :2] / eye[:, 2, None] * [fx, fy] + [cx, cy]
    fraction = cv2.intersectConvexConvex(polygon.astype(np.float32),
                                        np.float32([[0, 0], [1919, 0], [1919, 1439], [0, 1439]]))[0]
    area = abs(cv2.contourArea(polygon.astype(np.float32)))
    if area < 500 or fraction / area < .60:
        return {}, None
    footprint = raster(polygon / 7.5, (256, 192)) > 0
    y, x = np.where(footprint)
    depth, confidence = rgb_depth(SOURCE, frame)
    rays = np.column_stack(((x * 7.5 - cx) / fx, (y * 7.5 - cy) / fy, np.ones(len(x))))
    camera_normal = normal @ rotation[frame]
    expected = (eye[0] @ camera_normal) / (rays @ camera_normal)
    residual = depth[y, x] * .001 - expected
    agreement = (confidence[y, x] == 2) & (abs(residual) <= .11)
    coverage = float(agreement.mean())
    features = dict(projected_px2=round(area, 1), image_visible_fraction=round(fraction / area, 4),
                    target_view_cosine=round(float(facing), 4), target_depth_agreement=round(coverage, 4))
    if coverage < .70:
        return features, None
    gray = cv2.cvtColor(images[frame], cv2.COLOR_RGB2GRAY)
    mask = raster(polygon)
    supported = np.zeros_like(depth, dtype=np.uint8)
    supported[y[agreement], x[agreement]] = 255
    supported = cv2.resize(supported, SIZE, interpolation=cv2.INTER_NEAREST) & mask
    supported = cv2.erode(supported, np.ones((5, 5), np.uint8))
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    features["target_sharpness_laplacian_variance_native"] = round(float(lap[supported > 0].var()), 3)
    return features, supported


def finish_initial():
    images = NativeFrames(ARCHIVE / "dataset_audit", SIZE)
    source_split = json.loads((ARCHIVE / "splits/frame_split.json").read_text())
    rows = read_csv(SOURCE / "odometry.csv")
    position = columns(rows, "x", "y", "z")
    rotation = Rotation.from_quat(columns(rows, "qx", "qy", "qz", "qw")).as_matrix()
    intrinsics = columns(rows, "fx", "fy", "cx", "cy")
    times = columns(rows, "timestamp").ravel()
    times -= times[0]
    pts = np.loadtxt(ARCHIVE / "dataset_audit/video_pts_unedited.csv")
    if len(pts) != len(rows):
        raise ValueError("RGB and odometry ordinals differ")
    heldout = np.array(source_split["heldout"])
    heldout_images = np.asarray([thumbnail(images[int(f)]) for f in heldout], dtype=np.float32)
    board = anchor_board(position, rotation, intrinsics)
    corners = np.asarray(board["plane_corners_world_m"])
    normal = np.asarray(board["front_normal_world"])
    ranges = np.linalg.norm(position - corners.mean(axis=0), axis=1)
    possible_target = possible_target_visibility(corners, normal, position, rotation, intrinsics)
    audit_rows, pool = {}, {}
    for frame in source_split["fit"]:
        gap = abs(times[heldout] - times[frame])
        distance = np.linalg.norm(position[heldout] - position[frame], axis=1)
        angle = np.degrees(Rotation.from_matrix(rotation[frame].T @ rotation[heldout]).magnitude())
        im_gap = rmse_to(thumbnail(images[frame]), heldout_images)
        row = dict(frame_id=frame, time_s=round(times[frame], 6), target_range_m=round(ranges[frame], 5),
                   guarded_target_may_be_visible=bool(possible_target[frame]),
                   nearest_dev_seconds=round(float(gap.min()), 5), nearest_thumb_dev=int(heldout[im_gap.argmin()]),
                   nearest_thumb_rmse=round(float(im_gap.min()), 6), decision="eligible")
        if ranges[frame] < MIN_RANGE_M and possible_target[frame]:
            row["decision"] = "within_range_of_potentially_visible_target"
        elif gap.min() < .4 or np.any((distance < NEAR_METRES) & (angle < NEAR_DEGREES)):
            row["decision"] = "near_initial_development_view"
        elif im_gap.min() < MAX_THUMBNAIL_RMSE:
            row["decision"] = "near_development_thumbnail"
        else:
            bin_id = int(times[frame] / TEMPORAL_BIN_S)
            pool.setdefault(bin_id, []).append(frame)
        audit_rows[frame] = row
    fit = []
    # Choose the sharpest supported panel view in each bin, otherwise the middle eligible exposure.
    for frames in pool.values():
        observations = [target_support(f, images, position, rotation, intrinsics, corners, normal)[0]
                        if ranges[f] >= MIN_RANGE_M else {} for f in frames]
        scored = [row.get("target_sharpness_laplacian_variance_native", -1) for row in observations]
        middle = frames[len(frames) // 2]
        chosen = ANCHOR if ANCHOR in frames else max(zip(scored, frames), key=lambda pair: (pair[0], -abs(pair[1] - middle)))[1]
        fit.append(chosen)
        for frame, observation in zip(frames, observations):
            audit_rows[frame].update(observation, decision="fit" if frame == chosen else "spatially_redundant_time_bin")
    if ANCHOR not in fit:
        raise ValueError("The board anchor must be an admissible fit frame")
    fit.sort()
    outputs, mask_previews, thumb_groups = [], [], {"initial_fit": {}, "initial_development": {}}
    for frame in sorted(fit + heldout.tolist()):
        image = images[frame]
        group = "initial_fit" if frame in fit else "initial_development"
        thumb_groups[group][frame] = thumbnail(image)
        row = record(SOURCE.name, "newscan_walkthrough", frame, group,
                     str(ARCHIVE / "dataset_audit/native_rgb.bin"), hashlib.sha256(image).hexdigest(),
                     {"odometry": round(float(times[frame]), 9), "video_pts": float(pts[frame])})
        row.update(camera(rows, frame), image_cache_row=images.index[frame], rgb_hash_encoding="decoded rgb24 bytes")
        if group == "initial_fit":
            for modality in ("depth", "confidence"):
                path = SOURCE / modality / f"{frame:06}.png"
                row[modality] = {"path": path.as_posix(), "sha256": sha(path)}
            features, support = (target_support(frame, images, position, rotation, intrinsics, corners, normal)
                                 if ranges[frame] >= MIN_RANGE_M else ({}, None))
            row["target_range_m"] = round(float(ranges[frame]), 5)
            row["target_audit"] = features
            if support is not None:
                path = OUT / "masks/initial" / f"{frame:06}.png"
                save_png(path, support)
                row["target_mask"] = {"path": path.as_posix(), "sha256": sha(path),
                                      "positive_pixels": int(np.count_nonzero(support))}
                mask_previews.append((frame, image, support))
        outputs.append(row)
    audit_fields = list(dict.fromkeys(key for row in audit_rows.values() for key in row))
    write_csv(OUT / "initial_selection.csv", [{key: row.get(key, "") for key in audit_fields}
                                               for row in audit_rows.values()])
    write_json(OUT / "splits/frame_split.json", {"fit": fit, "heldout": heldout.tolist(),
                                                  "withheld": sorted(set(range(len(rows))) - set(fit))})
    write_json(OUT / "dataset_audit/preflight.json", {"native_rgb_size": SIZE})
    write_json(OUT / "initial_inputs.json", {"board": board, "fit_frames": [r for r in outputs if r["split"] == "initial_fit"]})
    contact(OUT / "initial_masks.jpg", mask_previews)
    return outputs, thumb_groups


def contact(path, images, cols=5, tile=230):
    height = tile * 4 // 3
    canvas = Image.new("RGB", (cols * tile, ((len(images) + cols - 1) // cols) * (height + 20)), "#171717")
    label = ImageDraw.Draw(canvas)
    for index, (frame, rgb, mask) in enumerate(images):
        x, y = index % cols * tile, index // cols * (height + 20)
        rgb = rgb.copy()
        area = mask > 0
        rgb[area] = np.rint(.60 * rgb[area] + .40 * np.array([0, 255, 170])).astype(np.uint8)
        img = cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
        canvas.paste(Image.fromarray(cv2.resize(img, (tile, height), interpolation=cv2.INTER_AREA)), (x, y))
        label.text((x + 4, y + height + 2), str(frame))
    canvas.save(path, quality=91)


def ocr_probe(crop):
    scaled = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    scaled = cv2.copyMakeBorder(scaled, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    ok, encoded = cv2.imencode(".png", scaled)
    if not ok:
        raise ValueError("OCR probe encoding failed")
    result = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "7", "-l", "eng"],
                            input=encoded.tobytes(), capture_output=True, check=True)
    return result.stdout.decode("utf-8").strip()


def stroke_widths(binary, transform):
    # Measured across five isolated vertical strokes on the reference line.
    strokes = [(9, 74), (9, 85), (15, 111), (15, 163), (15, 222)]
    result = []
    for y, x in strokes:
        dark = binary[y] == 0
        bounds = np.flatnonzero(np.diff(np.r_[False, dark, False]))
        start, stop = next((a, b) for a, b in zip(bounds[::2], bounds[1::2]) if a <= x < b)
        ends = np.float32([[[start - .5, y], [stop - .5, y]]])
        points = native(cv2.perspectiveTransform(ends, np.linalg.inv(transform))[0])
        result.append(dict(endpoints_native_px=points.tolist(), width_native_px=float(np.linalg.norm(points[1] - points[0]))))
    return {"method": "Otsu foreground span across manually specified vertical glyph stems, inverse-warped to native pixels",
            "samples": result, "median_native_px": float(np.median([r["width_native_px"] for r in result]))}


def finish_secondary():
    original = json.loads((SECONDARY / "candidate_manifest.json").read_text())
    capture = SECONDARY / original["capture_id"]
    rows = read_csv(capture / "odometry.csv")
    pts = subprocess.check_output(["ffprobe", "-v", "error", "-ignore_editlist", "1", "-select_streams", "v:0",
                                   "-show_entries", "frame=best_effort_timestamp_time", "-of", "json",
                                   str(capture / "rgb.mp4")], text=True)
    times = np.array([float(row["best_effort_timestamp_time"]) for row in json.loads(pts)["frames"]])
    times -= times[0]
    poses = {r["frame"]: r for r in json.loads((SECONDARY / "pose_screen.json").read_text())["matches"]}
    version = subprocess.check_output(["tesseract", "--version"], text=True).splitlines()[0]
    outputs, reference, thumb_groups, masks = [], [], {}, []
    for item in original["images"]:
        frame = item["frame"]
        path = SECONDARY / item["image"]
        digest = sha(path)
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if digest != item["sha256"] or bgr.shape[:2] != SIZE[::-1]:
            raise ValueError(f"Secondary frame identity changed for {frame}")
        group = item["role"]
        split = "development_reference" if group == "reference_candidate" else f"supplemental_{group}"
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        thumb_groups.setdefault(split, {})[frame] = thumbnail(rgb)
        row = record(original["capture_id"], item["window"], frame, split, path.as_posix(), hashlib.sha256(rgb).hexdigest(),
                     {"odometry": float(rows[frame]["timestamp"]) - float(rows[0]["timestamp"]),
                      "video_pts": float(times[frame])})
        row.update(camera(rows, frame), rgb_hash_encoding="decoded rgb24 bytes", image_file_sha256=digest,
                   pose_status="stage2_required")
        if group == "reference_candidate":
            upright = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
            quad = np.float32(REFERENCE_QUADS[frame])
            width = round(np.linalg.norm(quad[1] - quad[0]))
            height = round(np.linalg.norm(quad[3] - quad[0]))
            straight = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
            transform = cv2.getPerspectiveTransform(quad, straight)
            crop = cv2.warpPerspective(upright, transform, (width, height), flags=cv2.INTER_LINEAR)
            _, binary = cv2.threshold(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 0, 255,
                                      cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            crop_path = OUT / "development" / f"{frame:06}_line.png"
            save_png(crop_path, crop)
            reason = {3248: "source blur", 3296: "source blur", 3376: None,
                      3440: "weak archived disjoint-feature agreement; Stage 2 registration needed"}[frame]
            row["reference_status"] = "frozen_source_reference_pending_pose" if reason is None else "excluded_from_pilot_scoring"
            details = dict(frame_id=frame, source_sha256=digest, reference_status=row["reference_status"], reason=reason,
                           polygon_native_px=native(quad).tolist(), crop=crop_path.as_posix(), crop_sha256=sha(crop_path),
                           development_ocr_raw=ocr_probe(crop), development_ocr_otsu=ocr_probe(binary),
                           archived_disjoint_feature_screen_960px=poses[frame]["check"].get("median_px"))
            if frame == 3376:
                if details["development_ocr_otsu"] != ANSWER:
                    raise ValueError(f"Frame 3376 thresholded line OCR was {details['development_ocr_otsu']!r}")
                mask_path = OUT / "development/003376_score_mask.png"
                save_png(mask_path, raster(native(quad)))
                details.update(exact_printed_answer=ANSWER, score_mask=mask_path.as_posix(), score_mask_sha256=sha(mask_path),
                               native_to_upright_then_crop_homography=transform.tolist(), crop_dimensions_px=[width, height],
                               stroke_width=stroke_widths(binary, transform))
            reference.append(details)
        else:
            # The body polygons were inspected on each source image. Trim the top 12% in both
            # groups to avoid the most exposed paper, and keep the display case entirely invalid.
            polygon = np.array(item["estimated_poster_polygon_native_px"], dtype=np.float64)
            polygon[0] += .12 * (polygon[1] - polygon[0])
            polygon[3] += .12 * (polygon[2] - polygon[3])
            mask = raster(polygon)
            mask = cv2.erode(mask, np.ones((7, 7), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
            mask_path = OUT / "masks/supplemental" / f"{frame:06}.png"
            save_png(mask_path, mask)
            row.update(assigned_arms=["C", "D"] if group == "targeted_revisit" else ["E"],
                       valid_mask={"path": mask_path.as_posix(), "sha256": sha(mask_path),
                                   "positive_pixels": int(np.count_nonzero(mask)), "native_polygon_before_erosion": polygon.tolist()})
            masks.append((frame, rgb, mask))
        outputs.append(row)
    supplements = [r for r in outputs if r["split"].startswith("supplemental_")]
    if ({r["frame_id"] for r in supplements if "E" in r["assigned_arms"]} != {0, 48, 80, 112}
            or {r["frame_id"] for r in supplements if "D" in r["assigned_arms"]} != {864, 912, 944, 976}):
        raise ValueError("The supplemental candidate groups changed")
    write_json(OUT / "supplemental_inputs.json", {"status": "candidate_only_pending_local_pose", "frames": supplements})
    write_json(OUT / "development/references.json", {"tool": version, "tesseract_args": "--psm 7 -l eng",
                                                      "normalization": "strip outer whitespace; otherwise exact",
                                                      "ocr_input": "upright line; perspective rectified; raw and grayscale Otsu variants; cubic x3; white 16 px border",
                                                      "records": reference})
    contact(OUT / "supplemental_masks.jpg", masks, cols=4)
    return outputs, thumb_groups


def duplicate_check(records, thumbnails):
    by_id = {(row["split"], row["frame_id"]): row for row in records}
    groups = list(thumbnails)
    audit = []
    for i, left in enumerate(groups):
        for right in groups[i+1:]:
            target_ids = list(thumbnails[right])
            stacked = np.array(list(thumbnails[right].values()), dtype=np.float32)
            best = min((float(scores.min()), key, target_ids[scores.argmin()])
                       for key, thumb in thumbnails[left].items() if (scores := rmse_to(thumb, stacked)).size)
            pair = dict(left=left, right=right, closest_thumb_rmse=best[0], closest_thumb_frame_ids=list(best[1:]))
            row1, row2 = (by_id[(group, frame)] for group, frame in zip((left, right), best[1:]))
            if row1["capture_id"] == row2["capture_id"]:
                pair["minimum_video_time_gap_s"] = min(
                    abs(by_id[(left, f)]["capture_seconds"]["video_pts"] - by_id[(right, q)]["capture_seconds"]["video_pts"])
                    for f in thumbnails[left] for q in thumbnails[right])
            audit.append(pair)
    hashes = [r["rgb_sha256"] for r in records]
    if len(hashes) != len(set(hashes)):
        raise ValueError("Identical content hash across manifest entries")
    write_json(OUT / "duplicate_audit.json", {"method": "same-raster 32x24 grayscale normalized RMSE; 0.035 alert threshold",
                                              "cross_capture_limit": "overlap from shifted viewpoints requires Stage 2 registration; no common pose frame yet",
                                              "pairs": audit})


def main():
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    initial, thumb_initial = finish_initial()
    secondary, thumb_secondary = finish_secondary()
    duplicate_check(initial + secondary, thumb_initial | thumb_secondary)
    with (OUT / "capture_manifest.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row in initial + secondary:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    print({group: len(rows) for group, rows in (thumb_initial | thumb_secondary).items()}, flush=True)


if __name__ == "__main__":
    main()
