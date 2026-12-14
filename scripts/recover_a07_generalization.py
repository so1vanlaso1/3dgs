"""Recover same-GPU A07 comparisons without changing the registered runner."""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Event
from uuid import uuid4

import a07_generalize as a07


PAIR_ERROR = "Different initialization, split, camera order, hardware or cutoff"
MATCHED = a07.ROOT.with_name("a07_generalization_matched")


def audit_pair(root, scene):
    identities = [
        a07.read_json(root / scene / arm / "completed.json")["identity"]
        for arm in a07.ARMS
    ]
    try:
        a07.score(root, scene)
    except ValueError as error:
        if str(error) != PAIR_ERROR:
            raise
        # The frozen scorer reaches this guard after validating both arms' files.
        differences = {
            key for key in identities[0].keys() | identities[1].keys()
            if identities[0].get(key) != identities[1].get(key)
        }
        devices = [identity["device"] for identity in identities]
        if differences != {"arm", "device"} or not all(devices):
            raise ValueError(f"{scene}: mismatched receipt fields {sorted(differences)}") from error
        print(f"{scene}: Uniform needs GPU {devices[0]} (originally {devices[1]})", flush=True)
        return devices[0]
    print(f"{scene}: both arms passed the original pairing checks", flush=True)
    return None


def link_arm(source, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_symlink():
        if output.resolve() != source.resolve():
            raise ValueError(f"Unexpected recovery link {output}")
    elif output.exists():
        raise ValueError(f"Expected a link to the original arm at {output}")
    else:
        output.symlink_to(source, target_is_directory=True)


def rerun_uniform(output, scene, device, threads, stopping):
    if stopping.is_set():
        return
    folder = output / scene / "uniform"
    if folder.is_symlink():
        raise ValueError(f"Expected an independent recovery arm at {folder}")
    if (folder / "completed.json").exists():
        a07.score(output, scene)
        print(f"Reusing recovered {scene} Uniform", flush=True)
        return
    if folder.exists() and not (folder / "trained.json").exists():
        folder.rename(folder.with_name(f"uniform_partial_{uuid4().hex[:8]}"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MAX_JOBS"):
        env[key] = str(threads)
    print(f"Recovering {scene} Uniform on GPU {device} with {threads} CPU threads", flush=True)
    a07.run_logged(
        [sys.executable, "-u", str(Path(a07.__file__).resolve()), str(output),
         "--run", "--worker", scene, "uniform"],
        env, output / f"{scene}_uniform.log", stopping=stopping,
    )
    a07.score(output, scene)


def recover(source, output, needs_gpu):
    import torch

    gpu_ids = a07.visible_gpu_ids()[:2]
    by_uuid = {
        str(torch.cuda.get_device_properties(i).uuid): token
        for i, token in enumerate(gpu_ids)
    }
    missing = set(needs_gpu.values()).difference(by_uuid)
    if missing:
        raise RuntimeError(f"A0 GPUs are unavailable: {sorted(missing)}")

    original = source / "protocol.json"
    protocol = output / "protocol.json"
    if protocol.exists():
        if a07.sha256(protocol) != a07.sha256(original):
            raise ValueError(f"Different protocol in recovery folder {output}")
    else:
        temporary = protocol.with_suffix(".json.tmp")
        temporary.write_bytes(original.read_bytes())
        temporary.replace(protocol)
    for scene in a07.OTHER:
        for arm in a07.ARMS:
            if arm == "a0" or scene not in needs_gpu:
                link_arm(source / scene / arm, output / scene / arm)

    cpu_total = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    stopping = Event()

    def lane(device, threads):
        for scene, uuid in needs_gpu.items():
            if by_uuid[uuid] == device:
                rerun_uniform(output, scene, device, threads, stopping)

    if needs_gpu:
        with ThreadPoolExecutor(max_workers=len(gpu_ids)) as pool:
            jobs = [pool.submit(lane, device, max(1, (cpu_total + 1 - i) // 2))
                    for i, device in enumerate(gpu_ids)]
            try:
                for job in as_completed(jobs):
                    job.result()
            finally:
                stopping.set()
    a07.campaign(output, a07.OTHER, run=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="rerun only the mismatched Uniform jobs")
    args = parser.parse_args()
    source = a07.ROOT
    with a07.lock(source / ".lock"):
        if a07.read_json(source / "protocol.json") != a07.plan():
            raise ValueError("The original campaign protocol does not match the current runner and inputs")
        needs_gpu = {}
        for scene in a07.OTHER:
            device = audit_pair(source, scene)
            if device is not None:
                needs_gpu[scene] = device
        print(f"{len(needs_gpu)} Uniform jobs need same-GPU timing", flush=True)
        if args.run:
            if MATCHED.is_symlink():
                raise ValueError(f"Use a separate recovery directory at {MATCHED}")
            with a07.lock(MATCHED / ".lock"):
                recover(source, MATCHED, needs_gpu)


if __name__ == "__main__":
    main()
