"""Run 3-seed RSICD 16-shot evaluation for zero_llm_iso_asym_vv12_5_11."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import runpy
from statistics import mean
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
PREV_RECORD = WORK / "rsicd_asym_dual_5_11_20261209"
PREV_RECORD_ARM = "asym_dual_5_11"
PREV_BIMORS_EXCL = WORK / "rsicd_native768_excl_attr_fusion_8_11_20261209"
PREV_BIMORS_EXCL_ARM = "native768_excl_attr_fusion_8_11"
PARENT_GATE = WORK / "rsicd_native768_visual_gate_8_11_20261208"
PARENT_GATE_ARM = "native768_visual_gate_8_11"
NATIVE = WORK / "rsicd_qwen_fica_clip_three_queries_layer8_native768_20261208"
ARM = "zero_llm_iso_asym_vv12_5_11"
LAYERS = (5, 6, 7, 8, 9, 10, 11)
USE_ISO_VISUAL = True
SEEDS = (1, 2, 3)

utils = runpy.run_path(str(NATIVE / "launch.py"))
runner, read_json, digest, classification_average = (
    utils[name] for name in ("runner", "read_json", "digest", "classification_average")
)


def collect(seed):
    import torch

    root = HERE / ARM / f"seed{seed}"
    rec_dir = PREV_RECORD / PREV_RECORD_ARM / f"seed{seed}"
    prev_dir = PREV_BIMORS_EXCL / PREV_BIMORS_EXCL_ARM / f"seed{seed}"
    gate_dir = PARENT_GATE / PARENT_GATE_ARM / f"seed{seed}"
    base_dir = WORK / "rsicd_lr_projection_20261203/high_frozen" / f"seed{seed}"

    observed, rec_res, prev_res, gate_res, reference = (
        read_json(folder / "result.json")
        for folder in (root, rec_dir, prev_dir, gate_dir, base_dir)
    )
    for res in (observed, rec_res, prev_res, gate_res, reference):
        assert (res["base_total"], res["new_total"]) == (1500, 1501)

    weights = torch.load(
        root / "train_base/prompt_learner/model-best.pth.tar",
        map_location="cpu",
        weights_only=False,
    )
    sd = weights["state_dict"]
    assert not any(k.startswith(("gap.", "cross_attn.", "meta_net.")) for k in sd)
    expected_mma = (10 if USE_ISO_VISUAL else 8) * len(LAYERS)
    assert len([k for k in sd if k.startswith("mma.")]) == expected_mma
    assert all(torch.isfinite(v).all() for v in sd.values())

    ablation = read_json(root / "new_best/attr_fusion_ablation.json")
    rec_ablation = read_json(rec_dir / "new_best/attr_fusion_ablation.json")
    gate_paired = read_json(gate_dir / "new_best/visual_gate_shuffle.json")
    assert ablation["n"] == 1501 and ablation["correct"][0] == observed["new_correct"]
    assert [p["classes"] for p in ablation["pairs"]] == [p["classes"] for p in gate_paired["pairs"]]

    return {
        "ours": observed,
        "prev_asym_dual_5_11": rec_res,
        "prev_excl_with_bimors": prev_res,
        "visual_gate_8_11": gate_res,
        "reproduced_bimors": reference,
        "best_epoch": weights["epoch"],
        "trainable_params": ablation["trainable_params"],
        "test_img_per_sec": ablation["test_img_per_sec"],
        "test_ms_per_img": ablation["test_ms_per_img"],
        "ablation": ablation,
        "rec_ablation": rec_ablation,
        "gate_paired": gate_paired,
    }


def launch(gpu: int):
    official = read_json(runner.REFERENCE / "protocol.json")
    for filename, expected in official["source_sha256"].items():
        assert digest(runner.SOURCE / filename) == expected, filename
    split_sha = digest(runner.REFERENCE / "data/RSICD/rsicd.json")
    assert split_sha == official["splits"]["rsicd.json"]

    protocol = {
        "dataset": "RSICD",
        "arm": ARM,
        "gpu": gpu,
        "seeds": list(SEEDS),
        "split_sha256": split_sha,
        "experiment_entry_sha256": digest(HERE / "entry.py"),
        "shots": 16,
        "epochs": 10,
        "batch": 4,
        "ctx_lr": 0.002,
        "mma_lr": 0.0015,
        "adapter_layers": list(LAYERS),
        "visual_hidden": 32,
        "text_hidden": 16,
        "use_iso_visual": USE_ISO_VISUAL,
        "prior_mode": "0llm_rs_multi",
        "loss": "CE(prompt) + 0.15*CE(prior_cls) + 0.15*CE(prior_vv12) + 2.0*L_tcos + 4.0*L_tgram; W_IMG=0",
        "inference": "0.80*(0.50*l_prompt + 0.50*l_prior_cls) + 0.20*l_prior_vv12",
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
        "ours",
        "prev_asym_dual_5_11",
        "prev_excl_with_bimors",
        "visual_gate_8_11",
        "reproduced_bimors",
    )
    classification = {
        name: classification_average([row[name] for row in rows.values()]) for name in arm_names
    }
    ablations = [row["ablation"] for row in rows.values()]
    sample_count = sum(r["n"] for r in ablations)
    n_modes = len(ablations[0]["modes"])
    fusion_ablation_agg = {
        "modes": ablations[0]["modes"],
        "n": sample_count,
        "new_accuracy": [
            100.0 * sum(r["correct"][i] for r in ablations) / sample_count for i in range(n_modes)
        ],
        "close_pair_errors": [sum(r["close_pair_errors"][i] for r in ablations) for i in range(n_modes)],
    }

    pair_classes = [p["classes"] for p in ablations[0]["pairs"]]
    pair_comparison = []
    for idx, cls_pair in enumerate(pair_classes):
        ours_err = sum(row["ablation"]["pairs"][idx]["mutual_errors"][0] for row in rows.values())
        rec_err = sum(row["rec_ablation"]["pairs"][idx]["mutual_errors"][0] for row in rows.values())
        gate_err = sum(row["gate_paired"]["pairs"][idx]["mutual_errors"][0] for row in rows.values())
        pair_comparison.append(
            {
                "classes": cls_pair,
                "visual_gate_8_11_errors_3seed": gate_err,
                "prev_asym_dual_5_11_errors_3seed": rec_err,
                "ours_errors_3seed": ours_err,
                "delta_vs_prev_record": ours_err - rec_err,
            }
        )

    runner.write_json(
        HERE / "comparison.json",
        {
            "dataset": "RSICD",
            "arm": ARM,
            "shots": 16,
            "gpu": gpu,
            "adapter_layers": list(LAYERS),
            "trainable_params": rows["1"]["trainable_params"],
            "mean_test_img_per_sec": mean(r["test_img_per_sec"] for r in rows.values()),
            "mean_test_ms_per_img": mean(r["test_ms_per_img"] for r in rows.values()),
            "H_definition": "harmonic mean of seed-mean Base and New",
            "classification": classification,
            "delta_vs_reproduced_bimors": {
                k: classification["ours"][k] - classification["reproduced_bimors"][k]
                for k in ("Base", "New", "H")
            },
            "delta_vs_prev_asym_dual_5_11": {
                k: classification["ours"][k] - classification["prev_asym_dual_5_11"][k]
                for k in ("Base", "New", "H")
            },
            "paired_fusion_modes_ablation": fusion_ablation_agg,
            "close_pair_3seed_comparison": pair_comparison,
            "per_seed": rows,
        },
    )
    print(f"{ARM} COMPARISON COMPLETE", flush=True)


if __name__ == "__main__":
    with (HERE / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(int(sys.argv[1]))
