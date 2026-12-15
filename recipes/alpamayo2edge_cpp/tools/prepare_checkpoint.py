# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Writes the FP8 weight files that the engine loads. See docs/checkpoint.md.

    python tools/prepare_checkpoint.py --model <dir> --vlm <dir>
    python tools/prepare_checkpoint.py --model <dir> --out <dir> [--quantized <file>] [--drafter <file>]

`--model` is a download of nvidia/Alpamayo2-Edge (BF16). `--quantized` is the FP8 checkpoint of the language model
and vision encoder written by the quantizer. `--drafter` is the drafter's `model.safetensors` (BF16).

With `--vlm`, the script only writes the vision encoder and language model of `--model` to that directory, in the
layout that the quantizer loads.

Output files in `--out`:

- `action-fp8.safetensors`: always written, from the action head in `--model`.
- `lm-fp8.safetensors` and `vision-fp8.safetensors`: written when `--quantized` is given.
- `drafter-fp8.safetensors`: written when `--drafter` is given.
- `action-scales.json` and `drafter-scales.json`: the activation ranges in `tools/scales/`, copied with their weight
  file. A scale file that is already in `--out` is kept.

The script runs on the CPU and writes the same bytes on every machine.
"""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import save_file
from safetensors.torch import save_file as save_torch_file

LM, VISION, PROJECTOR = "model.language_model.", "model.visual.", "model.projector."
LM_MATRIX = {"self_attn.o_proj": "o", "mlp.fc1": "fc1", "mlp.fc2": "fc2"}
LM_NORM = {"input_layernorm": "norm1", "post_attention_layernorm": "norm2"}
VISION_MATRIX = {"self_attn.q_proj": "q", "self_attn.k_proj": "k", "self_attn.v_proj": "v", "self_attn.out_proj": "o", "mlp.fc1": "fc1", "mlp.fc2": "fc2"}
VISION_NORM = {"layer_norm1": "norm1", "layer_norm2": "norm2"}
# Scales that the quantizer writes and the engine does not read. The engine uses a fixed scale for the Q and K codes
# of the language model, the vision attention kernels take fp16 q, k, and v, and the patch embedding is not quantized.
UNUSED = ("self_attn.q_proj.q_scale", "self_attn.k_proj.k_scale")
UNUSED_VISION = UNUSED + ("self_attn.v_proj.v_scale", "self_attn.q_scale", "embeddings.patch_embedding.weight", "embeddings.patch_embedding.weight_scale",
                          "embeddings.patch_embedding.input_scale")
EXPERT = {"expert.norm.weight": "final_norm", "action_out_proj.weight": "out_proj.weight", "action_out_proj.bias": "out_proj.bias",
          "action_in_proj.norm.weight": "in_proj.norm.weight", "action_in_proj.norm.bias": "in_proj.norm.bias",
          "action_in_proj.encoder.trunk.2.weight": "in_proj.rms.0", "action_in_proj.encoder.trunk.5.weight": "in_proj.rms.1",
          **{f"action_in_proj.encoder.trunk.{3 * j}.{leaf}": f"in_proj.linear.{j}.{leaf}" for j in range(3) for leaf in ("weight", "bias")}}
EXPERT_LAYER = {"input_layernorm.weight": "norm1", "post_attention_layernorm.weight": "norm2", "self_attn.o_proj.weight": "o",
                "mlp.fc1.weight": "fc1", "mlp.fc2.weight": "fc2"}
EXPERT_QKV = tuple(f"self_attn.{m}_proj.weight" for m in "qkv")
DRAFTER = {"fc.weight": "fc", "hidden_norm.weight": "hidden_norm", "norm.weight": "norm", "candidate_selector.hidden_projection.weight": "selector.projection",
           "candidate_selector.predecessor_codebook": "selector.predecessor", "candidate_selector.successor_codebook": "selector.successor"}
DRAFTER_LAYER = {"input_layernorm.weight": "norm1", "post_attention_layernorm.weight": "norm2", "self_attn.q_norm.weight": "q_norm",
                 "self_attn.k_norm.weight": "k_norm", "attention_conv.base_kernel": "attention_base", "mlp_conv.base_kernel": "mlp_base",
                 "attention_conv.kernel_projection.weight": "attention_conv", "mlp_conv.kernel_projection.weight": "mlp_conv",
                 "self_attn.o_proj.weight": "o", "mlp.down_proj.weight": "down"}
DRAFTER_FP16 = ("hidden_norm", "attention_conv", "mlp_conv", "selector.projection", "selector.predecessor", "selector.successor")
DRAFTER_E4M3 = ("fc", "o", "down")
VLM_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json", "generation_config.json")
SCALES = Path(__file__).resolve().parent / "scales"    # Activation ranges measured for the released weights.
E4M3 = torch.float8_e4m3fn
E4M3_MAX = 448.0


def original(folder: Path, prefix: str) -> dict:
    """Return the tensors whose names start with `prefix` from all .safetensors files in `folder`."""
    out = {}
    for shard in sorted(Path(folder).glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            out.update({k: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)})
    if not out:
        raise FileNotFoundError(f"no tensor named {prefix}* in the .safetensors files of {folder}")
    return out


def original_tensor(folder: Path, name: str):
    """Return one tensor by exact name from the .safetensors shards in `folder`."""
    for shard in sorted(Path(folder).glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            if name in f.keys():
                return f.get_tensor(name)
    raise FileNotFoundError(f"no tensor named {name} in the .safetensors files of {folder}")


def verify_matches(reference, candidate, label: str, max_rel_err: float = 0.1):
    """Fail if `candidate` does not match `reference` within `max_rel_err` relative L2 error."""
    ref = reference.float()
    cand = candidate.float()
    if ref.shape != cand.shape:
        raise SystemExit(f"--quantized was not made from the model in --model ({label} shape {tuple(cand.shape)} != {tuple(ref.shape)})")
    denom = float(ref.norm())
    diff = float((ref - cand).norm())
    if denom == 0.0:
        if diff > 0.0:
            raise SystemExit(f"--quantized was not made from the model in --model ({label} differs from zero tensor)")
        return
    if diff / denom > max_rel_err:
        raise SystemExit(f"--quantized was not made from the model in --model ({label} differs by {diff / denom:.3f})")


def default_scales(name: str, out_dir: Path):
    """Copy the activation ranges measured for the released weights to the checkpoint, unless it has a scale file."""
    target = out_dir / name
    if target.exists():
        print(f"kept {target}", flush=True)
        return
    shutil.copy(SCALES / name, target)
    print(f"{SCALES / name} -> {target}", flush=True)


def vlm_checkpoint(model_dir: Path, out_dir: Path):
    """Write the vision encoder and language model of the BF16 model as a checkpoint of their own for the quantizer."""
    if model_dir.resolve() == out_dir.resolve():
        raise SystemExit("--model and --vlm must point to different directories")
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {k.removeprefix("vlm."): v for k, v in original(model_dir, "vlm.").items()}
    save_torch_file(tensors, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    vlm = dict(config["vlm_config"])
    vlm.setdefault("transformers_version", config.get("transformers_version"))
    (out_dir / "config.json").write_text(json.dumps(vlm, indent=2) + "\n", encoding="utf-8")
    for name in VLM_FILES:
        shutil.copy(model_dir / name, out_dir / name)
    # The quantizer calls the processor with its default arguments. The model needs the token types of the prompt,
    # and the processor returns them only with this setting.
    path = out_dir / "tokenizer_config.json"
    tokenizer = json.loads(path.read_text(encoding="utf-8"))
    tokenizer["return_mm_token_type_ids"] = True
    path.write_text(json.dumps(tokenizer, indent=2) + "\n", encoding="utf-8")
    print(f"{len(tensors)} tensors, {sum(v.numel() * v.element_size() for v in tensors.values()) / 2**30:.2f} GiB -> {out_dir}", flush=True)


def e4m3_matrix(out: dict, w, name: str):
    """Store a weight matrix as E4M3 codes with one scale. The scale is the largest absolute value / 448.

    A matrix of zeros has no largest value to scale by. It gets the scale 1 / 448, and its codes are zero.
    """
    scale = (w.float().abs().max().item() or 1.0) / E4M3_MAX
    out[name] = (w.float() / scale).clamp(-E4M3_MAX, E4M3_MAX).to(E4M3).view(torch.uint8).cpu().numpy()
    out[name + ".weight_scale"] = np.float64([scale])


class Quantized:
    """The FP8 checkpoint written by the quantizer. Records which tensors were read."""

    def __init__(self, path: Path):
        self.file = safe_open(str(path), framework="pt")
        self.names, self.used = set(self.file.keys()), set()

    def get(self, name: str):
        self.used.add(name)
        return self.file.get_tensor(name)

    def half(self, name: str):
        """Return a floating-point tensor as an FP16 array. NumPy has no BF16 type, so a BF16 tensor is converted."""
        return self.get(name).to(torch.float16).numpy()

    def codes(self, name: str):
        w = self.get(name)
        if w.dtype != E4M3:
            raise SystemExit(f"{name} is {w.dtype}, expected E4M3 codes")
        return w.view(torch.uint8).numpy()

    def scale(self, name: str):
        return np.float32([float(self.get(name))])

    def layers(self, prefix: str) -> int:
        return 1 + max(int(n[len(prefix):].split(".")[0]) for n in self.names if n.startswith(prefix))

    def check(self, prefixes: tuple, unused: tuple):
        """Fail if a tensor under `prefixes` was neither read nor listed in `unused`."""
        left = sorted(n for n in self.names - self.used if n.startswith(prefixes) and not n.endswith(unused))
        if left:
            raise SystemExit("checkpoint tensors not in the name map:\n  " + "\n  ".join(left))


def language_model(src: Quantized, model_dir: Path, out_dir: Path):
    """Write lm-fp8.safetensors. The q, k, and v matrices of each layer are fused into one matrix with one scale."""
    out, layers = {}, src.layers(LM + "layers.")
    # Verify that the quantized language model comes from the BF16 model in --model, not an earlier checkpoint.
    verify_matches(original_tensor(model_dir, "vlm." + LM + "embed_tokens.weight"), src.file.get_tensor(LM + "embed_tokens.weight"),
                   "language model embedding", max_rel_err=1e-2)
    verify_matches(original_tensor(model_dir, "vlm." + LM + "norm.weight"), src.file.get_tensor(LM + "norm.weight"),
                   "language model final norm", max_rel_err=1e-2)
    for key in ("lm_head", f"{LM}layers.0.self_attn.o_proj", f"{LM}layers.{layers - 1}.mlp.fc2"):
        ref = original_tensor(model_dir, "vlm." + key + ".weight")
        dequant = src.file.get_tensor(key + ".weight").float() * float(src.file.get_tensor(key + ".weight_scale"))
        verify_matches(ref, dequant, key)

    def matrix(name, ours):
        out[ours] = src.codes(name + ".weight")
        out[ours + ".in_scale"], out[ours + ".weight_scale"] = src.scale(name + ".input_scale"), src.scale(name + ".weight_scale")

    for i in range(layers):
        p = f"{LM}layers.{i}."
        for name, ours in LM_NORM.items():
            out[f"layers.{i}.{ours}"] = src.half(p + name + ".weight")
        for name, ours in LM_MATRIX.items():
            matrix(p + name, f"layers.{i}.{ours}")
        # q, k, and v read the same input. Dequantize each with its own scale, stack them, and round to E4M3 with
        # the largest of the three scales.
        qkv = [p + f"self_attn.{m}_proj" for m in "qkv"]
        scales = [float(src.get(n + ".weight_scale")) for n in qkv]
        inputs = {float(src.get(n + ".input_scale")) for n in qkv}
        if len(inputs) != 1:
            raise SystemExit(f"layer {i}: q, k, and v have different input scales {sorted(inputs)}")
        real = torch.cat([src.get(n + ".weight").float() * s for n, s in zip(qkv, scales)], 0)
        out[f"layers.{i}.qkv"] = (real / max(scales)).clamp(-E4M3_MAX, E4M3_MAX).to(E4M3).view(torch.uint8).numpy()
        out[f"layers.{i}.qkv.in_scale"], out[f"layers.{i}.qkv.weight_scale"] = np.float32([inputs.pop()]), np.float32([max(scales)])
        out[f"layers.{i}.v_scale"] = src.scale(p + "self_attn.v_proj.v_scale")
    out["final_norm"] = src.half(LM + "norm.weight")
    matrix("lm_head", "lm_head")
    out["embedding"] = src.half(LM + "embed_tokens.weight")
    src.check((LM, "lm_head"), UNUSED)
    write(out, out_dir / "lm-fp8.safetensors", layers)


def vision(src: Quantized, model_dir: Path, out_dir: Path):
    """Write vision-fp8.safetensors. The patch embedding is taken unquantized from the BF16 model."""
    out, layers = {}, src.layers(VISION + "encoder.layers.")

    def matrix(name, ours):
        out[ours + ".weight"], out[ours + ".bias"] = src.codes(name + ".weight"), src.half(name + ".bias")
        out[ours + ".in_scale"], out[ours + ".weight_scale"] = src.scale(name + ".input_scale"), src.scale(name + ".weight_scale")

    def norm(name, ours):
        out[ours + ".weight"], out[ours + ".bias"] = (src.get(f"{name}.{leaf}").float().numpy() for leaf in ("weight", "bias"))

    for i in range(layers):
        p = f"{VISION}encoder.layers.{i}."
        for name, ours in VISION_MATRIX.items():
            matrix(p + name, f"layers.{i}.{ours}")
        for name, ours in VISION_NORM.items():
            norm(p + name, f"layers.{i}.{ours}")
    matrix(PROJECTOR + "linear_fc1", "projector.fc1")
    matrix(PROJECTOR + "linear_fc2", "projector.fc2")
    norm(PROJECTOR + "norm", "projector.norm")
    norm(VISION + "post_layernorm", "post_norm")
    out["position_table"] = src.half(VISION + "embeddings.position_embedding.weight")
    # The patch embedding of the BF16 model stores each patch as (row, column, channel). The engine receives pixels as
    # (channel, row, column), so the columns are reordered.
    name = VISION + "embeddings.patch_embedding."
    (w,) = original(model_dir, "vlm." + name + "weight").values()
    w = w.float()
    quantized = src.file.get_tensor(name + "weight").float() * float(src.file.get_tensor(name + "weight_scale"))
    verify_matches(w, quantized, "vision patch embedding")
    proj_ref = original_tensor(model_dir, "vlm." + PROJECTOR + "linear_fc2.weight")
    proj_dequant = src.file.get_tensor(PROJECTOR + "linear_fc2.weight").float() * float(src.file.get_tensor(PROJECTOR + "linear_fc2.weight_scale"))
    verify_matches(proj_ref, proj_dequant, "vision projector fc2")
    side = round((w.shape[1] // 3) ** 0.5)
    out["patch.weight"] = w.reshape(w.shape[0], side, side, 3).permute(0, 3, 1, 2).reshape(w.shape[0], -1).half().numpy()
    out["patch.bias"] = src.half(name + "bias")
    src.check((VISION, PROJECTOR), UNUSED_VISION)
    write(out, out_dir / "vision-fp8.safetensors", layers)


def action_head(model_dir: Path, out_dir: Path):
    """Write action-fp8.safetensors. The q, k, and v matrices of each layer are stacked into one matrix."""
    # The checkpoint names the action head's tensors expert.expert.* (its layers and final norm) and expert.action_*:
    # without the first prefix, they are the names in EXPERT and expert.layers.<i>.
    src = {k.removeprefix("expert."): v.half() for k, v in original(model_dir, "expert.").items()}
    out, used = {}, set()

    def take(name):
        used.add(name)
        return src[name]

    for name, ours in EXPERT.items():
        out[ours] = take(name).cpu().numpy()
    layers = 1 + max(int(k.split(".")[2]) for k in src if k.startswith("expert.layers."))
    for i in range(layers):
        p = f"expert.layers.{i}."
        e4m3_matrix(out, torch.cat([take(p + n) for n in EXPERT_QKV], 0), f"layers.{i}.qkv")
        for leaf, ours in EXPERT_LAYER.items():
            w = take(p + leaf)
            if w.dim() == 2:
                e4m3_matrix(out, w, f"layers.{i}.{ours}")
            else:
                out[f"layers.{i}.{ours}"] = w.cpu().numpy()
    unmapped = sorted(set(src) - used)
    if unmapped:
        raise SystemExit("action head tensors not in the name map:\n  " + "\n  ".join(unmapped))
    write(out, out_dir / "action-fp8.safetensors", layers)


def drafter(source: Path, out_dir: Path):
    """Write drafter-fp8.safetensors from the drafter's BF16 weights."""
    from safetensors.torch import load_file
    src = load_file(str(source))
    out, used = {}, set()

    def take(name):
        used.add(name)
        return src[name]

    def put(w, ours):
        leaf = ours.split(".", 2)[-1] if ours.startswith("layers.") else ours
        if leaf in DRAFTER_E4M3:
            e4m3_matrix(out, w, ours)
        else:
            out[ours] = (w.half() if leaf in DRAFTER_FP16 else w.float()).contiguous().numpy()

    for name, ours in DRAFTER.items():
        put(take(name), ours)
    layers, context = 1 + max(int(k.split(".")[1]) for k in src if k.startswith("layers.")), []
    for i in range(layers):
        p = f"layers.{i}."
        q, k, v = (take(f"{p}self_attn.{m}_proj.weight") for m in "qkv")
        e4m3_matrix(out, torch.cat([q, k, v], 0), p + "qkv")
        e4m3_matrix(out, torch.cat([take(p + "mlp.gate_proj.weight"), take(p + "mlp.up_proj.weight")], 0), p + "gate_up")
        context += [k, v]
        for leaf, ours in DRAFTER_LAYER.items():
            put(take(p + leaf), p + ours)
    # K and V of all layers in one matrix: the drafter projects its context rows for every layer at once.
    e4m3_matrix(out, torch.cat(context, 0), "context_kv")
    unmapped = sorted(set(src) - used)
    if unmapped:
        raise SystemExit("drafter tensors not in the name map:\n  " + "\n  ".join(unmapped))
    write(out, out_dir / "drafter-fp8.safetensors", layers)


def write(out: dict, path: Path, layers: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    # One metadata entry: the file then has the same bytes in every run.
    save_file(out, str(path), metadata={"contents": f"{layers} layers; uint8 tensors are E4M3 codes"})
    print(f"{len(out)} tensors, {layers} layers, {sum(v.nbytes for v in out.values()) / 2**30:.2f} GiB -> {path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", type=Path, required=True, help="directory with the BF16 model (a download of nvidia/Alpamayo2-Edge)")
    ap.add_argument("--out", type=Path, help="output directory: the checkpoint directory of the engine")
    ap.add_argument("--vlm", type=Path, help="write the vision encoder and language model to this directory for the quantizer, and exit")
    ap.add_argument("--quantized", type=Path, help="FP8 checkpoint of the language model and vision encoder (.safetensors)")
    ap.add_argument("--drafter", type=Path, help="BF16 weights of the drafter (model.safetensors)")
    a = ap.parse_args()
    if a.vlm:
        vlm_checkpoint(a.model, a.vlm)
        return
    if not a.out:
        ap.error("--out is required without --vlm")
    # Stage all converted files outside --out and publish only after every requested conversion and validation succeeds,
    # so a failure leaves any existing checkpoint in --out untouched.
    out_resolved = a.out.resolve()
    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_resolved.parent, prefix=".prepare-checkpoint-") as stage_name:
        stage = Path(stage_name)
        action_head(a.model, stage)
        if a.quantized:
            src = Quantized(a.quantized)
            language_model(src, a.model, stage)
            vision(src, a.model, stage)
        if a.drafter:
            drafter(a.drafter, stage)
        a.out.mkdir(parents=True, exist_ok=True)
        for produced in sorted(stage.iterdir()):
            target = a.out / produced.name
            os.replace(produced, target)
            print(f"published -> {target}", flush=True)
    default_scales("action-scales.json", a.out)
    if a.drafter:
        default_scales("drafter-scales.json", a.out)


if __name__ == "__main__":
    main()
