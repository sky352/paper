"""Minimal decoupled dual-tower adapters (blocks 8-11) + exclusivity multi-attribute fusion + text-only geometric anchor reg.

Key properties:
  - 0.335M trainable params (4 shared ctx tokens + 4 decoupled 32-d visual/text adapters; NO BiMoRS legacy overhead)
  - Visual encoder freely adapts to overhead remote sensing (W_IMG = 0) guided by CE(l_fused) + 0.25 * CE(l_excl)
  - Text branch regularized ONLY by smooth cosine + inter-class Gram geometry preservation against frozen CLIP+Qwen anchor
    (prevents late-epoch Base overfitting on ctx + text adapters without static L1 friction or visual lock-in)
"""
from functools import partial
import hashlib
import json
from pathlib import Path
import runpy
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SRC = WORK / "author_repro_20261201/src"
CACHE_PATH = WORK / "rsicd_qwen_fica_clip_three_queries_layer8_linear_20261204/class_features.pt"
sys.path.insert(0, str(SRC))

import trainers.bimors as bimors  # noqa: E402

LAYERS = (5, 6, 7, 8, 9, 10, 11)
HIDDEN = 32
SCALE = 0.001
INIT_SEED = 202612081
MMA_LR = 0.0015
ALPHA_FUSE = 0.50
LAMBDA_AUX = 0.25
EXCL_BETA = 15.0
W_TXT_COS = 2.0
W_TXT_GRAM = 4.0

output_dir = Path(sys.argv[sys.argv.index("--output-dir") + 1])
new_eval = "--eval-only" in sys.argv and sys.argv[-1] == "new"
FUSION_MODE = "excl"


def label_key(name: str) -> str:
    return "".join(ch for ch in name.casefold() if ch.isalnum())


class ScaleGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, factor):
        ctx.factor = factor
        return value

    @staticmethod
    def backward(ctx, gradient):
        return gradient * ctx.factor, None


class DualAdapterUnit(nn.Module):
    def __init__(self, visual_width: int = 768, text_width: int = 512, hidden: int = HIDDEN):
        super().__init__()
        self.visual_down = nn.Linear(visual_width, hidden)
        self.visual_up = nn.Linear(hidden, visual_width)
        self.text_down = nn.Linear(text_width, hidden)
        self.text_up = nn.Linear(hidden, text_width)
        for proj in (self.visual_down, self.visual_up, self.text_down, self.text_up):
            nn.init.kaiming_normal_(proj.weight, mode="fan_out", nonlinearity="relu")
            nn.init.zeros_(proj.bias)


def adapter_residual(block, inputs, output, *, down, up):
    value = block.ln_1(ScaleGradient.apply(inputs[0], SCALE))
    hidden = F.relu(down(value.float()))
    delta = ScaleGradient.apply(up(hidden) * SCALE, 1.0 / SCALE)
    return output + delta.to(output.dtype)


def compute_exclusivity_weights(candidate_captions: torch.Tensor, beta: float = EXCL_BETA):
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


class DecoupledTxtRegLearner(bimors.PromptLearner):
    adapter_layers = LAYERS

    def __init__(self, cfg, classnames, clip_model):
        super().__init__(cfg, classnames, clip_model)
        assert self.n_ctx == 4 and self.ctx.shape == (4, 512)
        del self.meta_net
        del self.gap
        del self.cross_attn

        # Precompute pure frozen CLIP template embedding BEFORE attaching text adapter hooks!
        with torch.no_grad():
            ft_tmpl = F.normalize(clip_model.encode_text(self.tokenized_prompts).float(), dim=-1)

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(INIT_SEED + cfg.SEED)
            self.mma = nn.ModuleDict({str(layer): DualAdapterUnit() for layer in self.adapter_layers})

        vision_blocks = clip_model.visual.transformer.resblocks
        text_blocks = clip_model.transformer.resblocks
        assert len(vision_blocks) == len(text_blocks) == 12
        for layer in self.adapter_layers:
            unit = self.mma[str(layer)]
            vision_blocks[layer - 1].register_forward_hook(
                partial(adapter_residual, down=unit.visual_down, up=unit.visual_up)
            )
            text_blocks[layer - 1].register_forward_hook(
                partial(adapter_residual, down=unit.text_down, up=unit.text_up)
            )

        cached = torch.load(CACHE_PATH, map_location="cpu", weights_only=True)
        indices = {label_key(lbl): i for i, lbl in enumerate(cached["labels"])}
        ordered = torch.stack([cached["features"][indices[label_key(name)]] for name in classnames])
        attrs, weights, margins = compute_exclusivity_weights(ordered, EXCL_BETA)
        ft_excl = F.normalize((attrs * weights.unsqueeze(-1)).sum(dim=1), dim=-1)
        ft_anchor = F.normalize(0.5 * ft_tmpl + 0.5 * ft_excl, dim=-1)

        self.register_buffer("candidate_captions", ordered, persistent=False)
        self.register_buffer("attrs_norm", attrs, persistent=False)
        self.register_buffer("excl_weights", weights, persistent=False)
        self.register_buffer("excl_margins", margins, persistent=False)
        self.register_buffer("ft_anchor", ft_anchor, persistent=False)

        n_params = sum(p.numel() for p in self.parameters())
        print(
            f"DECOUPLED_TXTREG layers={self.adapter_layers} width={HIDDEN} scale={SCALE} "
            f"alpha={ALPHA_FUSE} lambda_aux={LAMBDA_AUX} beta={EXCL_BETA} "
            f"w_txt_cos={W_TXT_COS} w_txt_gram={W_TXT_GRAM} trainable_params={n_params}",
            flush=True,
        )
        if "--eval-only" not in sys.argv:
            output_dir.mkdir(parents=True, exist_ok=True)
            sd = self.state_dict()
            hashes = {
                k: hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                for k, v in sd.items()
            }
            (output_dir / "initial.json").write_text(json.dumps({"sha256": hashes, "n_params": n_params}, indent=2))

    def forward(self):
        ctx = self.ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
        return self.construct_prompts(ctx, self.token_prefix, self.token_suffix)


def decoupled_txtreg_forward(self, image, caption=None, label=None, *, cached_tf=None):
    learner = self.prompt_learner
    fv_raw, _, _ = self.image_encoder(image.to(self.dtype))
    fv_f32 = F.normalize(fv_raw.float(), dim=-1)

    if cached_tf is None:
        prompts = learner()
        tf_raw = self.text_encoder(prompts, self.tokenized_prompts)
        tf_f32 = F.normalize(tf_raw.float(), dim=-1)
    else:
        tf_f32 = cached_tf

    scale_f32 = self.logit_scale.exp().float()
    logits_prompt = scale_f32 * (fv_f32 @ tf_f32.t())
    attr_sims = torch.einsum("bd,cmd->bcm", fv_f32, learner.attrs_norm)
    logits_excl = scale_f32 * (attr_sims * learner.excl_weights.unsqueeze(0)).sum(dim=-1)
    logits_unif = scale_f32 * attr_sims.mean(dim=-1)

    if FUSION_MODE == "prompt_only":
        logits_out = logits_prompt
    elif FUSION_MODE == "uniform":
        logits_out = (1.0 - ALPHA_FUSE) * logits_prompt + ALPHA_FUSE * logits_unif
    else:
        logits_out = (1.0 - ALPHA_FUSE) * logits_prompt + ALPHA_FUSE * logits_excl

    if not learner.training:
        return logits_out

    # Smooth text-only geometric anchor regularization (visual encoder stays 100% free for overhead adaptation!)
    ft_anchor = learner.ft_anchor
    loss_txt_cos = (1.0 - (tf_f32 * ft_anchor).sum(dim=-1)).mean()
    gram_target = ft_anchor @ ft_anchor.t()
    gram_adapted = tf_f32 @ tf_f32.t()
    loss_txt_gram = F.mse_loss(gram_adapted, gram_target)

    return (
        F.cross_entropy(logits_prompt, label)
        + LAMBDA_AUX * F.cross_entropy(logits_excl, label)
        + W_TXT_COS * loss_txt_cos
        + W_TXT_GRAM * loss_txt_gram
    )


def parse_without_image_caption(self, batch):
    return batch["img"].to(self.device), batch["label"].to(self.device), None


base_build_optimizer = bimors.build_optimizer
base_step = bimors.BiMoRS.forward_backward


def build_split_optimizer(modules, cfg):
    adapters = list(modules[0].mma.parameters())
    ctx_params = [modules[0].ctx]
    assert adapters and ctx_params
    groups = [
        {"params": ctx_params, "lr": cfg.LR, "name": "ctx"},
        {"params": adapters, "lr": MMA_LR, "name": "mma"},
    ]
    return base_build_optimizer(modules, cfg, param_groups=groups)


def audited_step(self, batch):
    if self.batch_idx == 0:
        rates = {g["name"]: g["lr"] for g in self.optim.param_groups}
        print(f"SPLIT_LR epoch={self.epoch + 1} ctx={rates['ctx']:.6g} mma={rates['mma']:.6g}", flush=True)
    return base_step(self, batch)


@torch.inference_mode()
def paired_new_test_decoupled(self, split=None):
    self.set_model_mode("eval")
    self.evaluator.reset()

    learner = self.model.prompt_learner
    names = self.dm.dataset.classnames
    features = F.normalize(learner.candidate_captions.float().mean(1), dim=-1)
    i, j = torch.triu_indices(len(names), len(names), 1, device=self.device)
    selected = (features @ features.T)[i, j].topk(10).indices
    pairs = list(zip(i[selected].tolist(), j[selected].tolist()))
    near = torch.zeros(len(names), len(names), dtype=torch.bool, device=self.device)
    for c, other in pairs:
        near[c, other] = near[other, c] = True

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    prompts = learner()
    tf_raw = self.model.text_encoder(prompts, self.model.tokenized_prompts)
    cached_tf = F.normalize(tf_raw.float(), dim=-1)
    scale_f32 = self.model.logit_scale.exp().float()

    mode_logits = {"excl": [], "uniform": [], "prompt_only": []}
    labels = []
    for batch in self.test_loader:
        image, label, _ = self.parse_batch_test(batch)
        fv_raw, _, _ = self.model.image_encoder(image.to(self.model.dtype))
        fv_f32 = F.normalize(fv_raw.float(), dim=-1)
        l_prompt = scale_f32 * (fv_f32 @ cached_tf.t())
        attr_sims = torch.einsum("bd,cmd->bcm", fv_f32, learner.attrs_norm)
        l_excl = scale_f32 * (attr_sims * learner.excl_weights.unsqueeze(0)).sum(dim=-1)
        l_unif = scale_f32 * attr_sims.mean(dim=-1)
        l_fused = (1.0 - ALPHA_FUSE) * l_prompt + ALPHA_FUSE * l_excl
        l_fused_u = (1.0 - ALPHA_FUSE) * l_prompt + ALPHA_FUSE * l_unif

        self.evaluator.process(l_fused, label)
        mode_logits["excl"].append(l_fused)
        mode_logits["uniform"].append(l_fused_u)
        mode_logits["prompt_only"].append(l_prompt)
        labels.append(label)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    label = torch.cat(labels)
    n = len(label)
    modes = ("excl", "uniform", "prompt_only")
    scores = torch.stack([torch.cat(mode_logits[m]) for m in modes])
    preds = scores.argmax(dim=2)
    right = preds.eq(label[None, :])
    confusions = torch.stack([
        torch.bincount(label * len(names) + pred, minlength=len(names) ** 2).reshape(len(names), len(names))
        for pred in preds
    ])
    ft_anchor = learner.ft_anchor
    txt_cos = (cached_tf * ft_anchor).sum(dim=-1).mean().item()
    txt_gram_mse = F.mse_loss(cached_tf @ cached_tf.t(), ft_anchor @ ft_anchor.t()).item()

    report = {
        "modes": list(modes),
        "n": int(n),
        "correct": right.sum(1).tolist(),
        "new_accuracy": [100.0 * c / n for c in right.sum(1).tolist()],
        "close_pair_errors": confusions[:, near].sum(1).tolist(),
        "trainable_params": sum(p.numel() for p in learner.parameters()),
        "eval_seconds": elapsed,
        "test_img_per_sec": n / elapsed,
        "test_ms_per_img": 1000.0 * elapsed / n,
        "new_text_anchor_cosine": txt_cos,
        "new_text_gram_mse": txt_gram_mse,
        "ctx_norm": learner.ctx.detach().float().norm().item(),
        "pairs": [
            {
                "classes": [names[c], names[o]],
                "mutual_errors": (confusions[:, c, o] + confusions[:, o, c]).tolist(),
            }
            for c, o in pairs
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "attr_fusion_ablation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return self.evaluator.evaluate()["accuracy"]


bimors.PromptLearner = DecoupledTxtRegLearner
bimors.CustomCLIP.forward = decoupled_txtreg_forward
bimors.BiMoRS.parse_batch_train = parse_without_image_caption
bimors.BiMoRS.parse_batch_test = parse_without_image_caption
bimors.build_optimizer = build_split_optimizer
bimors.BiMoRS.forward_backward = audited_step
if new_eval:
    bimors.BiMoRS.test = paired_new_test_decoupled

runpy.run_path(str(WORK / "diagnosis_20261201/entry.py"), run_name="__main__")
