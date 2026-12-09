"""Run and summarize the matched RSICD 16-shot evaluation on one GPU."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys


HERE = Path(__file__).resolve().parent
WORK = HERE.parent
REFERENCE = WORK / "rsicd_lr_projection_20261203"
CONTROL = WORK / "rsicd_qwen_fica_clip_three_queries_layer8_frozen_linear_20261204"
SHARED = WORK / "rsicd_qwen_fica_clip_three_queries_layer8_linear_20261204"
ARM = "qwen_fica_clip_three_queries_layer8_native768"
CONTROL_ARM = "qwen_fica_clip_three_queries_layer8_linear"
SEEDS = (1, 2, 3)
PAIR_NAMES = ("1-2", "1-3", "1-4", "2-3", "2-4", "3-4")
GEOMETRY_FIELDS = (
    "prototype_mean_cosine", "prototype_worst_pair_mean_cosine",
    "patch_map_mean_cosine", "within_class_dynamic_mean_cosine",
    "max_visual_weight", "raw_patch_mean_cosine",
)
sys.path.insert(0, str(REFERENCE))
import run as runner


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classification_average(rows):
    base = mean(row["base_best"] for row in rows)
    new = mean(row["new_best"] for row in rows)
    return {"Base": base, "New": new, "H": 2 * base * new / (base + new)}


def geometry_average(rows):
    metrics = {name: mean(row[name] for row in rows) for name in GEOMETRY_FIELDS}
    metrics["prototype_pair_mean_cosines"] = {
        pair: mean(row["prototype_pair_mean_cosines"][pair] for row in rows)
        for pair in PAIR_NAMES
    }
    return metrics


def collect(seed):
    run = HERE / ARM / f"seed{seed}"
    ref = REFERENCE / "high_frozen" / f"seed{seed}"
    control = CONTROL / CONTROL_ARM / f"seed{seed}"
    observed = read_json(run / "result.json")
    baseline = read_json(ref / "result.json")
    metrics = read_json(run / "new_best/fusion_diagnostics.json")
    previous = read_json(control / "new_best/fusion_diagnostics.json")
    assert "patch_projection=identity_768_kv_768_to_512" in (run / "train.log").read_text()
    assert read_json(run / "train_base/initial.json")["sha256"]["ctx"] == read_json(
        control / "train_base/initial.json"
    )["sha256"]["ctx"]
    for row in (observed, baseline):
        assert (row["base_total"], row["new_total"]) == (1500, 1501)
    for row in (metrics, previous):
        assert row["n"] == 1501 and all(math.isfinite(row[key]) for key in GEOMETRY_FIELDS)
        assert tuple(row["prototype_pair_mean_cosines"]) == PAIR_NAMES
        assert math.isclose(mean(row["prototype_pair_mean_cosines"].values()), row["prototype_mean_cosine"],
                            abs_tol=1e-7)
    assert abs(metrics["raw_patch_mean_cosine"] - metrics["projected_patch_mean_cosine"]) < 1e-7
    return {"native768": observed, "reproduced_bimors": baseline,
            "native768_geometry": metrics, "frozen512_geometry": previous}


def launch(gpu):
    protocol = read_json(CONTROL / "protocol.json")
    official = read_json(runner.REFERENCE / "protocol.json")
    for name, expected in official["source_sha256"].items():
        assert digest(runner.SOURCE / name) == expected, name
    assert digest(runner.REFERENCE / "data/RSICD/rsicd.json") == protocol["split_sha256"]
    assert digest(SHARED / "class_features.pt") == protocol["class_cache_sha256"]
    protocol.pop("linear_init_seed_offset", None)
    protocol.update(gpu=gpu, visual_projection="none before pooling", visual_prototype_width=768,
                    attention_query_width=512, attention_kv_width=768, attention_output_width=512,
                    attention_kv_init_seed_offset=20261208,
                    geometry_control=str(CONTROL), experiment_entry_sha256=digest(HERE / "entry.py"),
                    shared_entry_sha256=digest(SHARED / "entry.py"))
    runner.write_json(HERE / "protocol.json", protocol)
    runner.HERE = HERE
    runner.ENTRY = HERE / "entry.py"
    runner.ARMS = {ARM: ("0.009", "freeze_pt")}
    free = int(subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip())
    assert free >= 4096

    def work_seed(seed):
        def report(**state):
            runner.write_json(HERE / f"seed{seed}_status.json", dict(state, gpu=gpu))
            print(f"seed {seed} {state['stage']}", flush=True)
        runner.run_seed(ARM, seed, gpu, report)
        row = collect(seed)
        runner.write_json(HERE / f"seed{seed}_status.json", {"state": "complete", "seed": seed, "gpu": gpu})
        return str(seed), row

    with ThreadPoolExecutor(max_workers=min(3, max(1, free // 6144))) as pool:
        rows = dict(pool.map(work_seed, SEEDS))
    classification = {
        name: classification_average([row[name] for row in rows.values()])
        for name in ("native768", "reproduced_bimors")
    }
    geometry = {
        name: geometry_average([row[name] for row in rows.values()])
        for name in ("native768_geometry", "frozen512_geometry")
    }
    delta = {key: classification["native768"][key] - classification["reproduced_bimors"][key]
             for key in ("Base", "New", "H")}
    runner.write_json(HERE / "comparison.json", {
        "dataset": "RSICD", "shots": 16, "gpu": gpu,
        "baseline": "rsicd_lr_projection_20261203/high_frozen",
        "checkpoint": "Base-selected model-best used for Base, New, and diagnostics",
        "H_definition": "harmonic mean of seed-mean Base and New",
        "classification": classification, "delta_percentage_points": delta,
        "geometry": geometry, "per_seed": rows,
    })
    print("NATIVE768 COMPARISON COMPLETE", flush=True)


if __name__ == "__main__":
    with (HERE / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(int(sys.argv[1]))
