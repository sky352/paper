"""Run the missing RSICD learning-rate and text-projection controls."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime, timezone


HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "author_repro_20261201"
SOURCE = REFERENCE / "src"
ENTRY = HERE.parent / "diagnosis_20261201" / "entry.py"
ARMS = {
    "low_frozen": ("0.0002", "freeze_pt"),
    "high_frozen": ("0.009", "freeze_pt"),
    "high_trained": ("0.009", ""),
}


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def record(**fields):
    fields["time_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(HERE / "status.json", fields)
    print(json.dumps(fields), flush=True)


def counts(path):
    log = path.read_text()
    return [int(re.findall(r"\* " + key + r": ([\d,]+)", log)[-1].replace(",", ""))
            for key in ("correct", "total")]


def run_seed(arm, seed, gpu=4, report=record):
    lr, mode = ARMS[arm]
    directory = HERE / arm / f"seed{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    result = directory / "result.json"
    if result.is_file():
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", BIMORS_DIAG=mode)
    trainer_args = [sys.executable, "-u", str(ENTRY), "--root", str(REFERENCE / "data"),
                    "--seed", str(seed), "--trainer", "BiMoRS",
                    "--dataset-config-file", "configs/datasets/rsicd.yaml",
                    "--config-file", "configs/trainers/BiMoRS/vit_b16_c4_ep10_batch1_ctxv1.yaml"]
    opts = ["DATASET.NUM_SHOTS", "16", "DATALOADER.NUM_WORKERS", "4", "OPTIM.LR", lr]
    trained = directory / "train_base"
    stages = [("train", ["--output-dir", str(trained)], "base")]
    stages.extend((f"eval_{group}_best", ["--output-dir", str(directory / f"{group}_best"),
                  "--model-dir", str(trained), "--eval-only"], group) for group in ("base", "new"))
    for stage, flags, group in stages:
        log = directory / (stage + ".log")
        # Repeat after a failed process. Keep completed stages intact on restarts.
        if (directory / (stage + ".done")).is_file():
            continue
        report(state="running", arm=arm, seed=seed, stage=stage, log=str(log))
        with log.open("w") as handle:
            subprocess.run(trainer_args + flags + opts + ["DATASET.SUBSAMPLE_CLASSES", group],
                           cwd=SOURCE, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
        if stage == "train":
            lines = log.read_text()
            assert "epoch [10/10]" in lines and (trained / "token_gen/model-best.pth.tar").is_file()
            assert ("DIAGNOSTIC: text projection frozen" in lines) == (mode == "freeze_pt")
        else:
            assert counts(log)[1] == {"base": 1500, "new": 1501}[group]
        (directory / (stage + ".done")).touch()
    base, nb = counts(directory / "eval_base_best.log")
    new, nn = counts(directory / "eval_new_best.log")
    b, n = 100 * base / nb, 100 * new / nn
    write_json(result, {"arm": arm, "seed": seed, "lr": float(lr), "projection": mode or "trained",
                        "base_best": b, "new_best": n, "H_same_best_checkpoint": 2*b*n/(b+n),
                        "base_correct": base, "base_total": nb, "new_correct": new, "new_total": nn})
    print(f"FINISHED {arm} seed{seed} Base={b:.3f} New={n:.3f} H={2*b*n/(b+n):.3f}", flush=True)


def main():
    with (HERE / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = json.loads((REFERENCE / "protocol.json").read_text())
        split_hash = hashlib.sha256((REFERENCE / "data/RSICD/rsicd.json").read_bytes()).hexdigest()
        assert split_hash == manifest["splits"]["rsicd.json"]
        for filename, expected in manifest["source_sha256"].items():
            assert hashlib.sha256((SOURCE / filename).read_bytes()).hexdigest() == expected, filename
        verified = json.loads((REFERENCE / "verification.json").read_text())["runs"]
        assert all(verified[f"rsicd/seed{s}"]["passed"] for s in (1, 2, 3))
        write_json(HERE / "protocol.json", {"dataset": "RSICD", "gpu": 4, "seeds": [1, 2, 3],
                   "reference": str(REFERENCE), "split_sha256": split_hash, "arms": ARMS,
                   "frozen_control": str(ENTRY), "checkpoint": "highest Base test, paired Base/New",
                   "baseline": "reuse low LR trained projection", "precision": "fp16"})
        try:
            for seed in (1, 2, 3):
                for arm in ARMS:
                    run_seed(arm, seed)
        except Exception as exc:
            current = json.loads((HERE / "status.json").read_text())
            current.update(state="failed", error=str(exc))
            record(**current)
            raise
        record(state="complete")


if __name__ == "__main__":
    main()
