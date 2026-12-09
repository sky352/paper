"""Run 3-seed matched RSICD evaluation for Exclusivity-Weighted Attribute Fusion on visual_gate_8_11."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import runpy
from statistics import mean
import subprocess
import sys


HERE = Path(__file__).resolve().parent
WORK = HERE.parent
PARENT = WORK / "rsicd_native768_visual_gate_8_11_20261208"
PARENT_ARM = "native768_visual_gate_8_11"
GATE_9_11 = WORK / "rsicd_native768_visual_gate_9_11_20261208"
GATE_9_11_ARM = "native768_visual_gate_9_11"
CONTROL = WORK / "rsicd_native768_mma_9_11_split_lr_20261208"
CONTROL_ARM = "native768_mma_9_11_split_lr"
NATIVE = WORK / "rsicd_qwen_fica_clip_three_queries_layer8_native768_20261208"
ARM = "native768_excl_attr_fusion_8_11"
LAYERS = (8, 9, 10, 11)
SEEDS = (1, 2, 3)

utils = runpy.run_path(str(NATIVE / "launch.py"))
runner, read_json, digest, classification_average = (
    utils[name] for name in ("runner", "read_json", "digest", "classification_average")
)


def collect(seed):
    import torch

    root = HERE / ARM / f"seed{seed}"
    parent_dir = PARENT / PARENT_ARM / f"seed{seed}"
    gate911_dir = GATE_9_11 / GATE_9_11_ARM / f"seed{seed}"
    control_dir = CONTROL / CONTROL_ARM / f"seed{seed}"
    base_dir = WORK / "rsicd_lr_projection_20261203/high_frozen" / f"seed{seed}"

    observed, parent_res, gate911_res, prior_res, reference = (
        read_json(folder / "result.json")
        for folder in (root, parent_dir, gate911_dir, control_dir, base_dir)
    )
    for res in (observed, parent_res, gate911_res, prior_res, reference):
        assert (res["base_total"], res["new_total"]) == (1500, 1501)

    initial = read_json(root / "train_base/initial.json")["sha256"]
    parent_initial = read_json(parent_dir / "train_base/initial.json")["sha256"]
    assert initial == parent_initial

    weights = torch.load(
        root / "train_base/prompt_learner/model-best.pth.tar",
        map_location="cpu",
        weights_only=False,
    )
    adapters = {name: val for name, val in weights["state_dict"].items() if name.startswith("mma.")}
    assert len(adapters) == 8 * len(LAYERS)
    assert all(torch.isfinite(val).all() for val in adapters.values())

    log = (root / "train.log").read_text()
    assert f"VISUAL_GATE_LAYERS={LAYERS}" in log
    assert "EXCL_ATTR_FUSION alpha=0.2 lambda_aux=0.25 beta=15.0 extra_params=0" in log
    assert "MMA_LR epoch=2 existing=0.009 mma=0.0015" in log

    paired_shuffle = read_json(root / "new_best/visual_gate_shuffle.json")
    fusion_ablation = read_json(root / "new_best/attr_fusion_ablation.json")
    parent_paired = read_json(parent_dir / "new_best/visual_gate_shuffle.json")
    assert paired_shuffle["n"] == 1501 and paired_shuffle["correct"][0] == observed["new_correct"]
    assert fusion_ablation["n"] == 1501 and fusion_ablation["correct"][0] == observed["new_correct"]
    assert [p["classes"] for p in paired_shuffle["pairs"]] == [
        p["classes"] for p in parent_paired["pairs"]
    ]

    return {
        "excl_attr_fusion": observed,
        "parent_gate_8_11": parent_res,
        "gate_9_11": gate911_res,
        "shared_mma": prior_res,
        "reproduced_bimors": reference,
        "best_epoch": weights["epoch"],
        "paired_shuffle": paired_shuffle,
        "parent_paired_shuffle": parent_paired,
        "fusion_ablation": fusion_ablation,
    }


def launch(gpu: int):
    protocol = read_json(PARENT / "protocol.json")
    official = read_json(runner.REFERENCE / "protocol.json")
    for filename, expected in official["source_sha256"].items():
        assert digest(runner.SOURCE / filename) == expected, filename
    assert digest(runner.REFERENCE / "data/RSICD/rsicd.json") == protocol["split_sha256"]
    shared_dir = WORK / "rsicd_qwen_fica_clip_three_queries_layer8_linear_20261204"
    assert digest(shared_dir / "class_features.pt") == protocol["class_cache_sha256"]
    assert digest(PARENT / "entry.py") == protocol["experiment_entry_sha256"]

    protocol.update(
        gpu=gpu,
        parent_entry_sha256=protocol["experiment_entry_sha256"],
        experiment_entry_sha256=digest(HERE / "entry.py"),
        matched_gate_run=str(PARENT / PARENT_ARM),
        extra_trainable_parameters=0,
        attribute_fusion="0.80 * logits_prompt + 0.20 * logits_excl_attr; w_excl = softmax(15.0 * (self_sim - max_rival_sim))",
        auxiliary_loss="0.25 * CE(logits_excl_attr, label)",
    )
    runner.write_json(HERE / "protocol.json", protocol)
    runner.HERE, runner.ENTRY, runner.ARMS = HERE, HERE / "entry.py", {ARM: ("0.009", "freeze_pt")}

    free = int(
        subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
    )
    assert free >= 6144

    def train(seed):
        def report(**state):
            runner.write_json(HERE / f"seed{seed}_status.json", dict(state, gpu=gpu))
            print(f"seed {seed} {state['stage']}", flush=True)

        runner.run_seed(ARM, seed, gpu, report)
        row = collect(seed)
        runner.write_json(HERE / f"seed{seed}_status.json", {"state": "complete", "seed": seed, "gpu": gpu})
        return str(seed), row

    with ThreadPoolExecutor(max_workers=min(3, max(1, free // 6144))) as pool:
        rows = dict(pool.map(train, SEEDS))

    arm_names = (
        "excl_attr_fusion",
        "parent_gate_8_11",
        "gate_9_11",
        "shared_mma",
        "reproduced_bimors",
    )
    classification = {
        name: classification_average([row[name] for row in rows.values()]) for name in arm_names
    }
    delta_vs_bimors = {
        key: classification["excl_attr_fusion"][key] - classification["reproduced_bimors"][key]
        for key in ("Base", "New", "H")
    }
    delta_vs_parent = {
        key: classification["excl_attr_fusion"][key] - classification["parent_gate_8_11"][key]
        for key in ("Base", "New", "H")
    }

    shuffles = [row["paired_shuffle"] for row in rows.values()]
    sample_count = sum(r["n"] for r in shuffles)
    paired_shuffle_agg = {
        "n": sample_count,
        "new_accuracy": [
            100.0 * sum(r["correct"][i] for r in shuffles) / sample_count for i in (0, 1)
        ],
        "close_pair_errors": [sum(r["close_pair_errors"][i] for r in shuffles) for i in (0, 1)],
        "near_class_margins": [mean(r["near_class_margins"][i] for r in shuffles) for i in (0, 1)],
        "prediction_flips": sum(r["prediction_flips"] for r in shuffles),
    }

    ablations = [row["fusion_ablation"] for row in rows.values()]
    fusion_ablation_agg = {
        "modes": ablations[0]["modes"],
        "n": sample_count,
        "new_accuracy": [
            100.0 * sum(r["correct"][i] for r in ablations) / sample_count for i in (0, 1, 2)
        ],
        "close_pair_errors": [sum(r["close_pair_errors"][i] for r in ablations) for i in (0, 1, 2)],
    }

    pair_classes = [p["classes"] for p in shuffles[0]["pairs"]]
    pair_comparison = []
    for idx, cls_pair in enumerate(pair_classes):
        ours_err = sum(row["paired_shuffle"]["pairs"][idx]["mutual_errors"][0] for row in rows.values())
        parent_err = sum(
            row["parent_paired_shuffle"]["pairs"][idx]["mutual_errors"][0] for row in rows.values()
        )
        prompt_only_err = sum(
            row["fusion_ablation"]["pairs"][idx]["mutual_errors"][2] for row in rows.values()
        )
        pair_comparison.append(
            {
                "classes": cls_pair,
                "parent_gate_8_11_errors_3seed": parent_err,
                "excl_attr_fusion_errors_3seed": ours_err,
                "trained_prompt_only_errors_3seed": prompt_only_err,
                "delta_vs_parent": ours_err - parent_err,
            }
        )

    runner.write_json(
        HERE / "comparison.json",
        {
            "dataset": "RSICD",
            "shots": 16,
            "gpu": gpu,
            "visual_gate_layers": list(LAYERS),
            "layer8_prototype_features": "post-adapter layer 8 output",
            "baseline": "rsicd_lr_projection_20261203/high_frozen",
            "parent_baseline": "rsicd_native768_visual_gate_8_11_20261208",
            "H_definition": "harmonic mean of seed-mean Base and New",
            "classification": classification,
            "delta_vs_reproduced_bimors": delta_vs_bimors,
            "delta_vs_parent_gate_8_11": delta_vs_parent,
            "paired_correct_then_shuffled": paired_shuffle_agg,
            "paired_fusion_modes_ablation": fusion_ablation_agg,
            "close_pair_3seed_comparison": pair_comparison,
            "per_seed": rows,
        },
    )
    print("EXCL ATTR FUSION COMPARISON COMPLETE", flush=True)


if __name__ == "__main__":
    with (HERE / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(int(sys.argv[1]))
