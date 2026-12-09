"""Jointly train and fuse exclusivity-weighted Qwen-FICA multi-attribute logits with visual_gate_8_11."""
import json
import math
from pathlib import Path
import runpy

import torch
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SOURCE = WORK / "rsicd_native768_visual_gate_8_11_20261208/entry.py"
source, boundary, _ = SOURCE.read_text().rpartition("runpy.run_path(")
assert boundary
parent = {"__file__": str(SOURCE), "__name__": "visual_gate_8_11_parent"}
exec(compile(source, str(SOURCE), "exec"), parent)

gate = parent["gate"]
bimors = gate["bimors"]
shared = gate["shared"]
active = gate["active"]
output_dir = gate["output_dir"]
ParentLearner = parent["Gate8To11"]

ALPHA_FUSE = 0.20
LAMBDA_AUX = 0.25
EXCL_BETA = 15.0
FUSION_MODE = "excl"


def compute_exclusivity_weights(candidate_captions: torch.Tensor, beta: float = EXCL_BETA):
    """Parameter-free cross-class exclusivity weighting over the 3 attribute groups per class."""
    attrs = F.normalize(candidate_captions.float(), dim=-1)  # [C, 3, 512]
    n_cls, n_attr, _ = attrs.shape
    class_means = F.normalize(attrs.mean(dim=1), dim=-1)  # [C, 512]
    sim_to_classes = torch.einsum("cmd,kd->cmk", attrs, class_means)  # [C, 3, C]
    self_idx = torch.arange(n_cls, device=attrs.device).view(n_cls, 1, 1).expand(n_cls, n_attr, 1)
    self_sim = sim_to_classes.gather(2, self_idx).squeeze(-1)
    eye_mask = torch.eye(n_cls, device=attrs.device, dtype=torch.bool).unsqueeze(1)
    max_rival_sim = sim_to_classes.masked_fill(eye_mask, -1.0).amax(dim=-1)
    margins = self_sim - max_rival_sim  # [C, 3]
    weights = (beta * margins).softmax(dim=-1)  # [C, 3]
    return attrs, weights, margins


class ExclAttrFusionGate8To11(ParentLearner):
    """Identical parameters & init as Gate8To11; precomputes parameter-free exclusivity attribute buffers."""

    def __init__(self, cfg, classnames, clip_model):
        super().__init__(cfg, classnames, clip_model)
        attrs, weights, margins = compute_exclusivity_weights(self.candidate_captions, EXCL_BETA)
        self.register_buffer("attrs_norm", attrs, persistent=False)
        self.register_buffer("excl_weights", weights, persistent=False)
        self.register_buffer("excl_margins", margins, persistent=False)
        print(
            f"EXCL_ATTR_FUSION alpha={ALPHA_FUSE} lambda_aux={LAMBDA_AUX} "
            f"beta={EXCL_BETA} extra_params=0",
            flush=True,
        )


def forward_with_excl_fusion(
    self, image, caption, label=None, *, foreign_gates=None, exported_gates=None
):
    assert caption is None
    learner = self.prompt_learner
    state = gate["GatePass"](foreign_gates)
    ctx_token = active.set(state)
    try:
        encoder = self.image_encoder
        layer_outputs = []

        def capture(_module, _inputs, output):
            layer_outputs.append(output.transpose(0, 1))

        handle = encoder.transformer.resblocks[7].register_forward_hook(capture)
        try:
            image_features, _, final_tokens = encoder(image.to(self.dtype))
        finally:
            handle.remove()

        fv_f32 = F.normalize(image_features.float(), dim=-1)
        image_features_norm = fv_f32.to(image_features.dtype)

        assert len(layer_outputs) == 1
        patches = layer_outputs[0]
        if not learner.logged:
            assert patches.shape == final_tokens.shape and not torch.equal(patches, final_tokens)

        class_queries = learner.candidate_captions.flatten(0, 1).to(self.dtype)
        queries = class_queries.unsqueeze(0).expand(image.size(0), -1, -1)
        prompts = learner(patches, queries)

        scale_exp = self.logit_scale.exp()
        prompt_logits_list = []
        for candidate_prompts, image_feature in zip(prompts, image_features_norm):
            tf = self.text_encoder(candidate_prompts, self.tokenized_prompts)
            tf_norm = tf / tf.norm(dim=-1, keepdim=True)
            prompt_logits_list.append(scale_exp * image_feature @ tf_norm.t())
        logits_prompt = torch.stack(prompt_logits_list)

        assert tuple(state.gates) == learner.adapter_layers and state.text_passes == image.size(0)
        if exported_gates is not None:
            exported_gates.update({layer: value.detach() for layer, value in state.gates.items()})
    finally:
        active.reset(ctx_token)

    # Multi-attribute fine-grained semantic matching in adapted CLIP space (0 extra params)
    scale_f32 = scale_exp.float()
    attr_sims = torch.einsum("bd,cmd->bcm", fv_f32, learner.attrs_norm)  # [B, C, 3]
    logits_excl = scale_f32 * (attr_sims * learner.excl_weights.unsqueeze(0)).sum(dim=-1)
    logits_unif = scale_f32 * attr_sims.mean(dim=-1)

    if FUSION_MODE == "prompt_only":
        logits_out = logits_prompt
    elif FUSION_MODE == "uniform":
        logits_out = ((1.0 - ALPHA_FUSE) * logits_prompt.float() + ALPHA_FUSE * logits_unif).to(
            logits_prompt.dtype
        )
    else:
        logits_out = ((1.0 - ALPHA_FUSE) * logits_prompt.float() + ALPHA_FUSE * logits_excl).to(
            logits_prompt.dtype
        )

    if not learner.training:
        return logits_out

    ce_fused = F.cross_entropy(logits_out.float(), label)
    ce_attr = F.cross_entropy(logits_excl, label)
    sep = learner.map_loss
    learner.map_loss = None
    if learner.trace["first_sep_grad_norm"] is None:
        (grad,) = torch.autograd.grad(sep, learner.gap.assignment[2].weight, retain_graph=True)
        norm = grad.detach().float().norm().item()
        assert math.isfinite(norm) and norm > 0
        learner.trace["first_sep_grad_norm"] = norm

    return ce_fused + LAMBDA_AUX * ce_attr + 0.05 * sep


@torch.inference_mode()
def paired_new_test_with_fusion_ablation(self, split=None):
    global FUSION_MODE
    FUSION_MODE = "excl"
    accuracy = gate["paired_new_test"](self, split=split)

    # 3-way paired ablation on the exact same checkpoint: excl vs uniform vs prompt_only
    learner = self.model.prompt_learner
    names = self.dm.dataset.classnames
    features = F.normalize(learner.candidate_captions.float().mean(1), dim=-1)
    i, j = torch.triu_indices(len(names), len(names), 1, device=self.device)
    selected = (features @ features.T)[i, j].topk(10).indices
    pairs = list(zip(i[selected].tolist(), j[selected].tolist()))
    near = torch.zeros(len(names), len(names), dtype=torch.bool, device=self.device)
    for c, other in pairs:
        near[c, other] = near[other, c] = True

    modes = ("excl", "uniform", "prompt_only")
    mode_logits = {m: [] for m in modes}
    labels = []
    shared["new_eval"] = False
    try:
        for batch in self.test_loader:
            image, label, _ = self.parse_batch_test(batch)
            labels.append(label)
            for m in modes:
                FUSION_MODE = m
                mode_logits[m].append(self.model(image, None).float())
    finally:
        FUSION_MODE = "excl"
        shared["new_eval"] = True

    label = torch.cat(labels)
    scores = torch.stack([torch.cat(mode_logits[m]) for m in modes])  # [3, N, C]
    preds = scores.argmax(dim=2)
    right = preds.eq(label[None, :])
    confusions = torch.stack(
        [
            torch.bincount(label * len(names) + pred, minlength=len(names) ** 2).reshape(
                len(names), len(names)
            )
            for pred in preds
        ]
    )
    report = {
        "modes": list(modes),
        "n": int(len(label)),
        "correct": right.sum(1).tolist(),
        "new_accuracy": [100.0 * c / len(label) for c in right.sum(1).tolist()],
        "close_pair_errors": confusions[:, near].sum(1).tolist(),
        "exclusivity_weights_by_class": {
            names[idx]: [round(v, 4) for v in learner.excl_weights[idx].tolist()]
            for idx in range(len(names))
        },
        "pairs": [
            {
                "classes": [names[c], names[o]],
                "mutual_errors": (confusions[:, c, o] + confusions[:, o, c]).tolist(),
            }
            for c, o in pairs
        ],
    }
    (output_dir / "attr_fusion_ablation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return accuracy


bimors.PromptLearner = ExclAttrFusionGate8To11
bimors.CustomCLIP.forward = forward_with_excl_fusion
if shared["new_eval"]:
    bimors.BiMoRS.test = paired_new_test_with_fusion_ablation
runpy.run_path(str(WORK / "diagnosis_20261201/entry.py"), run_name="__main__")
