"""Verify independently that the published pilot rows match frozen inputs and arm receipts."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np

from register_split_or_rescan_stage2 import STAGE1, read, sha, write
from run_split_or_rescan_stage3 import ARMS, HORIZONS, OUTPUT, PROBE, UPDATES
from score_split_or_rescan_stage3 import CONTRASTS, read_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    out = parser.parse_args().output
    protocol = read(out / "protocol.json")
    summary = read(out / "scoring_summary.json")
    assert sha(out / "schedule.csv") == protocol["schedule_sha256"]
    assert sha(out / "allocation.npz") == protocol["allocation_sha256"]
    assert sha(STAGE1 / "verification.json") == protocol["stage1_verification_sha256"]
    assert all(sha(Path(path)) == digest for path, digest in protocol["frozen_payload_sha256"].items())
    stage1 = read(STAGE1 / "verification.json")["payload_sha256"]
    assert all(sha(STAGE1 / name) == digest for name, digest in stage1.items())
    assert set(read(out / "training_complete.json")["arms"]) == set(ARMS)
    schedule = read_csv(out / "schedule.csv")
    freeze = read(STAGE1 / "splits/frame_split.json")
    assert len(schedule) == UPDATES and sum(row["reserved"] == "True" for row in schedule) == 100
    assert [int(row["step"]) for row in schedule] == list(range(601, 1601))
    assert all(int(row["A"]) in freeze["fit"] and row["A"] == row["B"] and row["C"] == row["D"] for row in schedule)
    with np.load(PROBE / "growth_ids.npz") as native:
        expected = native["selected_split_ids"]
        eligible = native["eligible_ids"]
    with np.load(out / "allocation.npz") as allocation:
        added = allocation["added_ids"]
        assert len(added) == 16 and np.isin(added, eligible).all() and not np.isin(added, expected).any()
    all_swap_ids = []
    receipts = {}
    for arm in ARMS:
        folder = out / arm
        receipt = read(folder / "receipt.json")
        receipts[arm] = receipt
        branch = arm if arm in ("B", "C", "D", "E") else "A"
        allocate = arm in ("B", "D")
        with np.load(folder / "growth_ids.npz") as ids:
            actual, displaced = ids["selected"], ids["displaced"]
            assert np.array_equal(ids["eligible"], eligible) and np.array_equal(ids["native"], expected)
            if allocate:
                all_swap_ids.append(displaced)
                assert len(displaced) == len(added) and np.isin(displaced, expected).all()
                assert np.array_equal(actual, np.sort(np.r_[np.setdiff1d(expected, displaced), added]))
            else:
                assert len(displaced) == 0 and np.array_equal(actual, expected)
        growth = receipt["growth"]
        assert growth["before"] == 120000 and growth["eligible"] == len(eligible) == 27220
        assert growth["duplicated"] == growth["pruned"] == 0 and growth["split"] == len(actual) == 64
        assert growth["after"] == receipt["final_gaussians"] == 120064
        actual_updates = read_csv(folder / "updates.csv")
        assert len(actual_updates) == receipt["continuation_updates"] == UPDATES
        assert set(receipt["optimizer_steps_after"].values()) == {1601}
        assert all(np.isfinite(float(row["loss"])) for row in actual_updates)
        camera_order = hashlib.sha256()
        counts = Counter()
        for planned, got in zip(schedule, actual_updates):
            secondary = planned["reserved"] == "True" and branch in "CDE"
            role = "supplemental" if secondary else "initial"
            assert (got["step"], got["role"], got["frame"]) == (planned["step"], role, planned[branch])
            counts[(role, int(got["frame"]))] += 1
            camera_order.update(f"{got['step']},{role},{got['frame']}\n".encode())
        assert camera_order.hexdigest() == receipt["camera_order_sha256"]
        assert counts == {(row["role"], row["frame"]): row["updates"] for row in receipt["exposures"]}
        photo_updates = {frame: count for (role, frame), count in counts.items() if role == "supplemental"}
        assert photo_updates == {"C": {912: 50, 944: 50}, "D": {912: 50, 944: 50}, "E": {0: 50, 48: 50}}.get(arm, {})
        for h in HORIZONS:
            assert sha(folder / f"crop_{h:04}.png") == receipt["snapshots"][str(h)]["crop_sha256"]
        assert sha(folder / "pre.png") == receipt["pre_crop_sha256"]
    assert np.array_equal(*all_swap_ids)
    assert len({receipts[arm]["pre_state_sha256"] for arm in ARMS if arm != "A_live"}) == 1
    assert len({receipts[arm]["snapshots"]["0"]["shared_state_sha256"] for arm in ("A", "A_repeat", "C", "E")}) == 1
    assert receipts["B"]["snapshots"]["0"]["shared_state_sha256"] == receipts["D"]["snapshots"]["0"]["shared_state_sha256"]
    assert receipts["A"]["snapshots"]["0"]["shared_state_sha256"] == read(PROBE / "summary.json")["post_event_state_sha256"]
    lines = read_csv(out / "line_scores.csv")
    assert len(lines) == 1 + len(ARMS) * (1 + len(HORIZONS))
    assert any(row["arm"] == "source" and row["ocr_exact"] == "1" and row["cer"] == "0.0" for row in lines)
    scores = read_csv(out / "scores.csv")
    assert [row["arm"] for row in scores] == list("ABCDE")
    assert all(row["frame"] == "3376" and row["valid_pixels"] == scores[0]["valid_pixels"] for row in scores)
    assert all(int(row["shared_room_views"]) == len(freeze["heldout"]) == 76 for row in scores)
    room_rows = read_csv(out / "room_scores.csv")
    for arm in ("pre", *ARMS):
        assert [int(row["frame"]) for row in room_rows if row["arm"] == arm] == freeze["heldout"]
    contrasts = read_csv(out / "contrasts.csv")
    assert len(contrasts) == len(HORIZONS) * len(CONTRASTS)
    summary_by_arm = {row["arm"]: row for row in scores}
    for row in contrasts:
        if int(row["horizon"]) != UPDATES:
            continue
        for field, source, multiplier in (
                ("exact_gain_pp", "ocr_exact", 100), ("cer_reduction_pp", "cer", -100),
                ("local_psnr_db", "psnr_db", 1), ("local_ssim", "ssim", 1), ("off_target_psnr_db", "off_target_psnr_db", 1)):
            expected_value = sum(coef * float(summary_by_arm[arm][source])
                                 for arm, coef in CONTRASTS[row["contrast"]].items()) * multiplier
            assert abs(float(row[field]) - expected_value) < 1e-9
    replay = read_csv(out / "replay_checks.csv")
    assert len(replay) == 2 * (1 + len(HORIZONS))
    assert all(row["passed"] == "True" for row in replay) == summary["replay_passed"]
    assert all(row["ids_exact"] == "True" and row["operations_and_schedule_exact"] == "True" for row in replay)
    outputs = ["protocol.json", "schedule.csv", "allocation.json", "allocation.npz", "scores.csv", "line_scores.csv",
               "room_scores.csv", "contrasts.csv", "failure_ledger.csv", "line_parent_support.json", "matched_crops.png",
               "matched_room_views.jpg", "photo_audit.csv", "photo_diversity.csv", "replay_checks.csv", "scoring_summary.json"]
    outputs += [f"{arm}/{name}" for arm in ARMS for name in ("growth_ids.npz", "updates.csv", "receipt.json",
                                                          "post_event.pt", "final.pt")]
    write(out / "verification.json", {"matched_experiment_verified": True, "replay_passed": summary["replay_passed"],
                                     "arms": list("ABCDE"), "replays": ["A_live", "A_repeat"],
                                     "paired_room_views": 76, "paired_target_lines": 1,
                                     "checks": ["frozen inputs", "split IDs and counts", "schedules and exposures",
                                                "Adam update counts", "fixed crop hashes", "score coverage", "signed contrasts"],
                                     "payload_sha256": {name: sha(out / name) for name in outputs}})
    print("Stage 3 protocol, receipts, score coverage, contrasts, and artifacts verified.")


if __name__ == "__main__":
    main()

