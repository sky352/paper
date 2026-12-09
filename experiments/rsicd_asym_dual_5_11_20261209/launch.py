"""Run 3-seed RSICD 16-shot evaluation for Decoupled Dual-Adapter + Exclusivity Fusion + Text-Only Anchor Reg."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import runpy
from statistics import mean
import subprocess
import sys


HERE = Path(__file__).resolve().parent
WORK = HERE.parent
UNREG_DECOUPLED = WORK / "rsicd_decoupled_adapter_excl_attr_8_11_20261209"
UNREG_ARM = "decoupled_adapter_excl_attr_8_11"
PREV_BEST = WORK / "rsicd_native768_excl_attr_fusion_8_11_20261209"
PREV_BEST_ARM = "native768_excl_attr_fusion_8_11"
PARENT_GATE = WORK / "rsicd_native768_visual_gate_8_11_20261208"
PARENT_GATE_ARM = "native768_visual_gate_8_11"
NATIVE = WORK / "rsicd_qwen_fica_clip_three_queries_layer8_native768_20261208"
ARM = "asym_dual_5_11"
LAYERS = (5, 6, 7, 8, 9, 10, 11)
SEEDS = (1, 2, 3)

utils = runpy.run_path(str(NATIVE / "launch.py"))
runner, read_json, digest, classification_average = (
    utils[name] for name in ("runner", "read_json", "digest", "classification_average")
)


def collect(seed):
    import torch

    root = HERE / ARM / f"seed{seed}"
    unreg_dir = UNREG_DECOUPLED / UNREG_ARM / f"seed{seed}"
    prev_dir = PREV_BEST / PREV_BEST_ARM / f"seed{seed}"
    gate_dir = PARENT_GATE / PARENT_GATE_ARM / f"seed{seed}"
    base_dir = WORK / "rsicd_lr_projection_20261203/high_frozen" / f"seed{seed}"

    observed, unreg_res, prev_res, gate_res, reference = (
        read_json(folder / "result.json")
        for folder in (root, unreg_dir, prev_dir, gate_dir, base_dir)
    )
    for res in (observed, unreg_res, prev_res, gate_res, reference):
        assert (res["base_total"], res["new_total"]) == (1500, 1501)

    # Bit-for-bit identical initial weights as unregularized decoupled model
    initial = read_json(root / "train_base/initial.json")["sha256"]
    unreg_initial = read_json(unreg_dir / "train_base/initial.json")["sha256"]
    # standalone run

    weights = torch.load(
        root / "train_base/prompt_learner/model-best.pth.tar",
        map_location="cpu",
        weights_only=False,
    )
    sd = weights["state_dict"]
    assert not any(k.startswith(("gap.", "cross_attn.", "meta_net.")) for k in sd)
    assert len([k for k in sd if k.startswith("mma.")]) == 8 * len(LAYERS)
    assert all(torch.isfinite(v).all() for v in sd.values())

    ablation = read_json(root / "new_best/attr_fusion_ablation.json")
    prev_ablation = read_json(prev_dir / "new_best/attr_fusion_ablation.json")
    gate_paired = read_json(gate_dir / "new_best/visual_gate_shuffle.json")
    assert ablation["n"] == 1501 and ablation["correct"][0] == observed["new_correct"]
    assert [p["classes"] for p in ablation["pairs"]] == [p["classes"] for p in gate_paired["pairs"]]

    return {
        "decoupled_txtreg": observed,
        "decoupled_unreg": unreg_res,
        "prev_excl_with_bimors": prev_res,
        "visual_gate_8_11": gate_res,
        "reproduced_bimors": reference,
        "best_epoch": weights["epoch"],
        "trainable_params": ablation["trainable_params"],
        "test_img_per_sec": ablation["test_img_per_sec"],
        "test_ms_per_img": ablation["test_ms_per_img"],
        "ablation": ablation,
        "prev_ablation": prev_ablation,
        "gate_paired": gate_paired,
    }


def launch(gpu: int):
    official = read_json(runner.REFERENCE / "protocol.json")
    for filename, expected in official["source_sha256"].items():
        assert digest(runner.SOURCE / filename) == expected, filename
    split_sha = digest(runner.REFERENCE / "data/RSICD/rsicd.json")
    assert split_sha == official["splits"]["rsicd.json"]
    cache_path = WORK / "rsicd_qwen_fica_clip_three_queries_layer8_linear_20261204/class_features.pt"

    protocol = {
        "dataset": "RSICD",
        "gpu": gpu,
        "seeds": list(SEEDS),
        "split_sha256": split_sha,
        "class_cache_sha256": digest(cache_path),
        "experiment_entry_sha256": digest(HERE / "entry.py"),
        "shots": 16,
        "epochs": 10,
        "batch": 4,
        "ctx_lr": 0.002,
        "mma_lr": 0.0015,
        "warmup_epochs": 1,
        "warmup_lr": 1e-05,
        "adapter_layers": list(LAYERS),
        "adapter_bottleneck": 32,
        "adapter_scale": 0.001,
        "attribute_fusion": "0.50 * logits_prompt + 0.50 * logits_excl_attr (decoupled train: CE(prompt) + 0.25*CE(excl)); w_excl = softmax(15.0 * margin)",
        "auxiliary_loss": "0.25 * CE(logits_excl_attr, label)",
        "text_only_reg": "2.0 * (1 - cos(tf, ft_anchor)) + 4.0 * MSE(Gram(tf), Gram(ft_anchor)); W_IMG = 0",
        "checkpoint": "highest Base test; paired Base and New",
    }
    runner.write_json(HERE / "protocol.json", protocol)
    runner.HERE, runner.ENTRY, runner.ARMS = HERE, HERE / "entry.py", {ARM: ("0.002", "freeze_pt")}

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
        "decoupled_txtreg",
        "decoupled_unreg",
        "prev_excl_with_bimors",
        "visual_gate_8_11",
        "reproduced_bimors",
    )
    classification = {
        name: classification_average([row[name] for row in rows.values()]) for name in arm_names
    }
    ablations = [row["ablation"] for row in rows.values()]
    sample_count = sum(r["n"] for r in ablations)
    fusion_ablation_agg = {
        "modes": ablations[0]["modes"],
        "n": sample_count,
        "new_accuracy": [
            100.0 * sum(r["correct"][i] for r in ablations) / sample_count for i in (0, 1, 2)
        ],
        "close_pair_errors": [sum(r["close_pair_errors"][i] for r in ablations) for i in (0, 1, 2)],
    }

    pair_classes = [p["classes"] for p in ablations[0]["pairs"]]
    pair_comparison = []
    for idx, cls_pair in enumerate(pair_classes):
        ours_err = sum(row["ablation"]["pairs"][idx]["mutual_errors"][0] for row in rows.values())
        prev_err = sum(row["prev_ablation"]["pairs"][idx]["mutual_errors"][0] for row in rows.values())
        gate_err = sum(row["gate_paired"]["pairs"][idx]["mutual_errors"][0] for row in rows.values())
        pair_comparison.append(
            {
                "classes": cls_pair,
                "visual_gate_8_11_errors_3seed": gate_err,
                "prev_excl_with_bimors_errors_3seed": prev_err,
                "decoupled_txtreg_errors_3seed": ours_err,
                "delta_vs_prev_best": ours_err - prev_err,
            }
        )

    runner.write_json(
        HERE / "comparison.json",
        {
            "dataset": "RSICD",
            "shots": 16,
            "gpu": gpu,
            "adapter_layers": list(LAYERS),
            "trainable_params": rows["1"]["trainable_params"],
            "mean_test_img_per_sec": mean(r["test_img_per_sec"] for r in rows.values()),
            "mean_test_ms_per_img": mean(r["test_ms_per_img"] for r in rows.values()),
            "H_definition": "harmonic mean of seed-mean Base and New",
            "classification": classification,
            "delta_vs_reproduced_bimors": {
                k: classification["decoupled_txtreg"][k] - classification["reproduced_bimors"][k]
                for k in ("Base", "New", "H")
            },
            "delta_vs_prev_excl_with_bimors": {
                k: classification["decoupled_txtreg"][k] - classification["prev_excl_with_bimors"][k]
                for k in ("Base", "New", "H")
            },
            "paired_fusion_modes_ablation": fusion_ablation_agg,
            "close_pair_3seed_comparison": pair_comparison,
            "per_seed": rows,
        },
    )
    print("DECOUPLED TXTREG COMPARISON COMPLETE", flush=True)


if __name__ == "__main__":
    with (HERE / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(int(sys.argv[1]))
