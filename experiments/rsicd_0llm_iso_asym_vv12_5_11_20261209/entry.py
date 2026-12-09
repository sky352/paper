"""Asymmetric Dual-Tower + Layer-12 Dual-Granularity (CLS + v-v) Visual Readout.

Config:
  - LAYERS = (5, 6, 7, 8, 9, 10, 11)
  - VISUAL_HIDDEN = 32, TEXT_HIDDEN = 16
  - USE_ISO_VISUAL = True
  - PRIOR_MODE = "0llm_rs_multi" (zero beta=15 cross-class exclusivity hack)
  - Layer-12 v-v end-to-end supervision: W_CLS_AUX = 0.15, W_VV_AUX = 0.15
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

from clip import clip  # noqa: E402
import trainers.bimors as bimors  # noqa: E402

LAYERS = (5, 6, 7, 8, 9, 10, 11)
VISUAL_HIDDEN = 32
TEXT_HIDDEN = 16
USE_ISO_VISUAL = True
PRIOR_MODE = "0llm_rs_multi"
SCALE = 0.001
INIT_SEED = 202612081
MMA_LR = 0.0015
ALPHA_FUSE = 0.50
BETA_VV = 0.20
W_CLS_AUX = 0.15
W_VV_AUX = 0.15
W_TXT_COS = 2.0
W_TXT_GRAM = 4.0

RS_TEMPLATES = (
    "a photo of a {}.",
    "a satellite photo of a {}.",
    "an aerial view of a {}.",
    "an overhead remote sensing image of a {}.",
    "a top-down satellite image of a {}.",
    "a remote sensing scene of a {}.",
)

output_dir = Path(sys.argv[sys.argv.index("--output-dir") + 1])
new_eval = "--eval-only" in sys.argv and sys.argv[-1] == "new"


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


class AsymmetricAdapterUnit(nn.Module):
    def __init__(
        self,
        visual_width: int = 768,
        text_width: int = 512,
        visual_hidden: int = VISUAL_HIDDEN,
        text_hidden: int = TEXT_HIDDEN,
        use_iso_visual: bool = USE_ISO_VISUAL,
    ):
        super().__init__()
        self.visual_hidden = visual_hidden
        self.use_iso_visual = use_iso_visual
        self.visual_down = nn.Linear(visual_width, visual_hidden)
        self.visual_up = nn.Linear(visual_hidden, visual_width)
        self.text_down = nn.Linear(text_width, text_hidden)
        self.text_up = nn.Linear(text_hidden, text_width)
        for proj in (self.visual_down, self.visual_up, self.text_down, self.text_up):
            nn.init.kaiming_normal_(proj.weight, mode="fan_out", nonlinearity="relu")
            nn.init.zeros_(proj.bias)
        if use_iso_visual:
            k = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32) / 16.0
            self.register_buffer(
                "iso_kernel",
                k.view(1, 1, 3, 3).repeat(visual_hidden, 1, 1, 1).contiguous(),
                persistent=False,
            )
            self.iso_gate_low = nn.Parameter(torch.zeros(visual_hidden))
            self.iso_gate_high = nn.Parameter(torch.zeros(visual_hidden))


def visual_adapter_residual(block, inputs, output, *, unit: AsymmetricAdapterUnit):
    value = block.ln_1(ScaleGradient.apply(inputs[0], SCALE))
    hidden = F.relu(unit.visual_down(value.float()))
    if unit.use_iso_visual:
        h_cls = hidden[:1]
        h_p = hidden[1:]
        bsz = h_p.shape[1]
        grid = h_p.permute(1, 2, 0).reshape(bsz, unit.visual_hidden, 14, 14)
        grid_pad = F.pad(grid, (1, 1, 1, 1), mode="replicate")
        kernel = unit.iso_kernel.to(dtype=grid.dtype, device=grid.device)
        h_low = F.conv2d(grid_pad, kernel, groups=unit.visual_hidden)
        h_high = grid - h_low
        g_low = 0.5 * torch.tanh(unit.iso_gate_low).view(1, unit.visual_hidden, 1, 1)
        g_high = 0.5 * torch.tanh(unit.iso_gate_high).view(1, unit.visual_hidden, 1, 1)
        grid_out = grid + g_low * h_low + g_high * h_high
        h_p_out = grid_out.reshape(bsz, unit.visual_hidden, 196).permute(2, 0, 1)
        hidden = torch.cat([h_cls, h_p_out], dim=0)
    delta = ScaleGradient.apply(unit.visual_up(hidden) * SCALE, 1.0 / SCALE)
    return output + delta.to(output.dtype)


def text_adapter_residual(block, inputs, output, *, unit: AsymmetricAdapterUnit):
    value = block.ln_1(ScaleGradient.apply(inputs[0], SCALE))
    hidden = F.relu(unit.text_down(value.float()))
    delta = ScaleGradient.apply(unit.text_up(hidden) * SCALE, 1.0 / SCALE)
    return output + delta.to(output.dtype)


def compute_vv12_feature(visual_encoder, x11: torch.Tensor) -> torch.Tensor:
    blk12 = visual_encoder.transformer.resblocks[11]
    attn12 = blk12.attn
    d_model = attn12.embed_dim
    n_head = attn12.num_heads
    head_dim = d_model // n_head

    x11_p = x11[1:]  # [196, B, 768]
    h = blk12.ln_1(x11_p)
    w_v = attn12.in_proj_weight[2 * d_model :]
    b_v = attn12.in_proj_bias[2 * d_model :]
    v = F.linear(h, w_v, b_v)  # [196, B, 768]

    bsz = v.shape[1]
    vh = v.permute(1, 0, 2).reshape(bsz, 196, n_head, head_dim).permute(0, 2, 1, 3)  # [B, H, 196, D]
    attn_vv = torch.matmul(vh, vh.transpose(-2, -1)) * (head_dim ** -0.5)
    attn_vv = attn_vv.float().softmax(dim=-1).to(vh.dtype)
    vv = torch.matmul(attn_vv, vh).permute(0, 2, 1, 3).reshape(bsz, 196, d_model)
    vv_out = F.linear(vv, attn12.out_proj.weight, attn12.out_proj.bias)

    pv = visual_encoder.ln_post(vv_out) @ visual_encoder.proj  # [B, 196, 512]
    pv_norm = F.normalize(pv.float(), dim=-1)
    return F.normalize(pv_norm.mean(dim=1), dim=-1)


class AsymDualVVLearner(bimors.PromptLearner):
    adapter_layers = LAYERS

    def __init__(self, cfg, classnames, clip_model):
        super().__init__(cfg, classnames, clip_model)
        assert self.n_ctx == 4 and self.ctx.shape == (4, 512)
        del self.meta_net
        del self.gap
        del self.cross_attn

        with torch.no_grad():
            ft_tmpl = F.normalize(clip_model.encode_text(self.tokenized_prompts).float(), dim=-1)
            clean_names = [n.replace("_", " ") for n in classnames]
            rs_embs = []
            for tmpl in RS_TEMPLATES:
                tk = clip.tokenize([tmpl.format(n) for n in clean_names]).to(self.tokenized_prompts.device)
                rs_embs.append(F.normalize(clip_model.encode_text(tk).float(), dim=-1))
            ft_rs_multi = F.normalize(torch.stack(rs_embs, dim=0).mean(dim=0), dim=-1)

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(INIT_SEED + cfg.SEED)
            self.mma = nn.ModuleDict({str(layer): AsymmetricAdapterUnit() for layer in self.adapter_layers})

        vision_blocks = clip_model.visual.transformer.resblocks
        text_blocks = clip_model.transformer.resblocks
        assert len(vision_blocks) == len(text_blocks) == 12
        for layer in self.adapter_layers:
            unit = self.mma[str(layer)]
            vision_blocks[layer - 1].register_forward_hook(partial(visual_adapter_residual, unit=unit))
            text_blocks[layer - 1].register_forward_hook(partial(text_adapter_residual, unit=unit))

        self._l12_input = []

        def _capture_l12_in(mod, inputs):
            self._l12_input.clear()
            self._l12_input.append(inputs[0])

        vision_blocks[11].register_forward_pre_hook(_capture_l12_in)

        cached = torch.load(CACHE_PATH, map_location="cpu", weights_only=True)
        indices = {label_key(lbl): i for i, lbl in enumerate(cached["labels"])}
        ordered = torch.stack([cached["features"][indices[label_key(name)]] for name in classnames])
        attrs_norm = F.normalize(ordered.float(), dim=-1)
        ft_qwen_unif = F.normalize(attrs_norm.mean(dim=1), dim=-1)

        if PRIOR_MODE == "0llm_rs_multi":
            ft_prior = ft_rs_multi
            ft_anchor = ft_rs_multi
        else:
            ft_prior = ft_qwen_unif
            ft_anchor = F.normalize(0.5 * ft_tmpl + 0.5 * ft_qwen_unif, dim=-1)

        self.register_buffer("candidate_captions", ordered, persistent=False)
        self.register_buffer("ft_prior", ft_prior, persistent=False)
        self.register_buffer("ft_anchor", ft_anchor, persistent=False)

        n_params = sum(p.numel() for p in self.parameters())
        print(
            f"ASYM_VV12 layers={self.adapter_layers} v_hid={VISUAL_HIDDEN} t_hid={TEXT_HIDDEN} "
            f"iso={USE_ISO_VISUAL} prior={PRIOR_MODE} alpha={ALPHA_FUSE} beta_vv={BETA_VV} "
            f"w_cls={W_CLS_AUX} w_vv={W_VV_AUX} trainable_params={n_params}",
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


def asym_vv12_forward(self, image, caption=None, label=None, *, cached_tf=None):
    learner = self.prompt_learner
    fv_raw, _, _ = self.image_encoder(image.to(self.dtype))
    x11 = learner._l12_input.pop()
    fv_cls = F.normalize(fv_raw.float(), dim=-1)
    fv_vv = compute_vv12_feature(self.image_encoder, x11)

    if cached_tf is None:
        prompts = learner()
        tf_raw = self.text_encoder(prompts, self.tokenized_prompts)
        tf_f32 = F.normalize(tf_raw.float(), dim=-1)
    else:
        tf_f32 = cached_tf

    scale_f32 = self.logit_scale.exp().float()
    logits_prompt = scale_f32 * (fv_cls @ tf_f32.t())
    logits_prior_cls = scale_f32 * (fv_cls @ learner.ft_prior.t())
    logits_prior_vv = scale_f32 * (fv_vv @ learner.ft_prior.t())

    logits_global = (1.0 - ALPHA_FUSE) * logits_prompt + ALPHA_FUSE * logits_prior_cls
    logits_fused = (1.0 - BETA_VV) * logits_global + BETA_VV * logits_prior_vv

    if not learner.training:
        return logits_fused

    ft_anchor = learner.ft_anchor
    loss_txt_cos = (1.0 - (tf_f32 * ft_anchor).sum(dim=-1)).mean()
    loss_txt_gram = F.mse_loss(tf_f32 @ tf_f32.t(), ft_anchor @ ft_anchor.t())

    return (
        F.cross_entropy(logits_prompt, label)
        + W_CLS_AUX * F.cross_entropy(logits_prior_cls, label)
        + W_VV_AUX * F.cross_entropy(logits_prior_vv, label)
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
def paired_new_test_vv12(self, split=None):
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

    modes = ("dual_vv_raw", "dual_vv_z", "cls_global", "vv_only", "prompt_only")
    mode_logits = {m: [] for m in modes}
    labels = []
    for batch in self.test_loader:
        image, label, _ = self.parse_batch_test(batch)
        fv_raw, _, _ = self.model.image_encoder(image.to(self.model.dtype))
        x11 = learner._l12_input.pop()
        fv_cls = F.normalize(fv_raw.float(), dim=-1)
        fv_vv = compute_vv12_feature(self.model.image_encoder, x11)

        l_prompt = scale_f32 * (fv_cls @ cached_tf.t())
        l_prior_cls = scale_f32 * (fv_cls @ learner.ft_prior.t())
        l_prior_vv = scale_f32 * (fv_vv @ learner.ft_prior.t())

        l_global = (1.0 - ALPHA_FUSE) * l_prompt + ALPHA_FUSE * l_prior_cls
        l_fused_raw = (1.0 - BETA_VV) * l_global + BETA_VV * l_prior_vv

        g_z = (l_global - l_global.mean(dim=-1, keepdim=True)) / l_global.std(dim=-1, keepdim=True).clamp_min(1e-6)
        v_z = (l_prior_vv - l_prior_vv.mean(dim=-1, keepdim=True)) / l_prior_vv.std(dim=-1, keepdim=True).clamp_min(1e-6)
        l_fused_z = (1.0 - BETA_VV) * g_z + BETA_VV * v_z

        self.evaluator.process(l_fused_raw, label)
        mode_logits["dual_vv_raw"].append(l_fused_raw)
        mode_logits["dual_vv_z"].append(l_fused_z)
        mode_logits["cls_global"].append(l_global)
        mode_logits["vv_only"].append(l_prior_vv)
        mode_logits["prompt_only"].append(l_prompt)
        labels.append(label)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    label = torch.cat(labels)
    n = len(label)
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

    iso_stats = {}
    if USE_ISO_VISUAL:
        low_vals = [0.5 * torch.tanh(learner.mma[str(l)].iso_gate_low).abs().mean().item() for l in LAYERS]
        high_vals = [0.5 * torch.tanh(learner.mma[str(l)].iso_gate_high).abs().mean().item() for l in LAYERS]
        iso_stats = {"mean_abs_g_low": low_vals, "mean_abs_g_high": high_vals}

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
        "iso_gate_stats": iso_stats,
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


bimors.PromptLearner = AsymDualVVLearner
bimors.CustomCLIP.forward = asym_vv12_forward
bimors.BiMoRS.parse_batch_train = parse_without_image_caption
bimors.BiMoRS.parse_batch_test = parse_without_image_caption
bimors.build_optimizer = build_split_optimizer
bimors.BiMoRS.forward_backward = audited_step
if new_eval:
    bimors.BiMoRS.test = paired_new_test_vv12

runpy.run_path(str(WORK / "diagnosis_20261201/entry.py"), run_name="__main__")
