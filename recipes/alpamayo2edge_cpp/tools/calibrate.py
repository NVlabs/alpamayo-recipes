# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measures the activation ranges that the engine reads from the two JSON files. See docs/checkpoint.md.

    python tools/calibrate.py --checkpoint <dir> --model <dir> --samples <dir> [--drafter <file>]

Run the script on DRIVE AGX Thor after the engine is built. It requires PyTorch and `safetensors`.

`--checkpoint` is the directory with the four FP8 weight files. `--model` is a download of nvidia/Alpamayo2-Edge
(BF16). `--drafter` is the drafter's `model.safetensors` (BF16). `--samples` is a directory with one
`<name>/packed.safetensors` per calibration request, as for `a2e_run --set`.

For each sample, the engine runs the vision encoder and the language model, and the script reads the KV cache and
the outputs of the tapped layers from it. With these states, the script runs two parts of the model in PyTorch:

- the action head in FP32 with its BF16 weights, and
- the drafter in FP16 with its BF16 weights, in the draft-and-verify rounds that produce the text of the sample.

The script records the largest absolute value of each activation that the engine stores as E4M3.

Output files in `--checkpoint`:

- `action-scales.json`: always written.
- `drafter-scales.json`: written when `--drafter` is given.
"""

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

try:
    from alpamayo2edge_cpp.serve.engine import LIBRARY, STATE_KEYS, STATE_TAPS, STATE_VALUES, Engine
except ImportError:                                               # The package is not installed: import it from this checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from alpamayo2edge_cpp.serve.engine import LIBRARY, STATE_KEYS, STATE_TAPS, STATE_VALUES, Engine

WEIGHTS = ("vision-fp8.safetensors", "lm-fp8.safetensors", "action-fp8.safetensors", "drafter-fp8.safetensors")
ACTION_SCALES, DRAFTER_SCALES = "action-scales.json", "drafter-scales.json"
ACTION_RANGES = ("qkv_in", "q", "k", "v", "o_in", "fc1_in", "fc2_in")
DRAFTER_RANGES = ("qkv_in", "o_in", "gate_up_in", "down_in", "k", "v")
E4M3 = torch.float8_e4m3fn
E4M3_MAX = 448.0

# The model that the engine is built for (src/config.h).
FRAMES_OF = (3, 5, 3, 3, 3, 5)                                    # Frames per camera in a prompt.
QUERY_HEADS = 16
ROPE_THETA = 1e8
NORM_EPS = 1e-5
END_TOKEN, MOST_TEXT_TOKENS = 135084, 49
TRAJECTORIES, WAYPOINTS = 6, 64
NOISE_SEED = 43
FOURIER_FREQUENCIES, FOURIER_MAX_FREQUENCY = 10, 100.0
BLOCK, MASK_TOKEN, CANDIDATES, CACHE_ROWS = 32, 999, 16, 6656


def original(folder: Path, prefix: str) -> dict:
    """Return the tensors whose names start with `prefix` from all .safetensors files in `folder`."""
    out = {}
    for shard in sorted(Path(folder).glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            out.update({k: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)})
    if not out:
        raise FileNotFoundError(f"no tensor named {prefix}* in the .safetensors files of {folder}")
    return out


def rope_table(first: int, rows: int, dim: int, device, repeat: int = 1):
    """Return the RoPE table of `rows` text positions from `first`: fp32 [rows * repeat, dim], cosines then sines."""
    positions = (first + torch.arange(rows, device=device, dtype=torch.float64)).repeat(repeat)
    angle = positions[:, None] * ROPE_THETA ** (-torch.arange(0, dim, 2, device=device, dtype=torch.float64) / dim)
    return torch.cat([angle.cos(), angle.sin()], 1).float()


def rotate(x, table):
    """Apply RoPE to x [rows, heads, dim] with table [rows, dim]."""
    h = x.shape[-1] // 2
    c, s = table[:, None, :h], table[:, None, h:]
    return torch.cat([x[..., :h] * c - x[..., h:] * s, x[..., h:] * c + x[..., :h] * s], -1)


def rmsnorm(x, w, eps=NORM_EPS):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w.float()


def linear(x, w, bias=None):
    """x @ w.T in FP32, rounded to FP16."""
    out = x.float() @ w.float().T
    return (out if bias is None else out + bias.float()).half()


def attend(q, k, v):
    """q [rows, query heads, dim], k and v [kv heads, length, dim] -> [rows, query heads, dim]."""
    _, heads, dim = q.shape
    k, v = (t.repeat_interleave(heads // t.shape[0], 0) for t in (k, v))
    scores = torch.einsum("rhd,hld->hrl", q, k) * dim ** -0.5
    return torch.einsum("hrl,hld->rhd", torch.softmax(scores, -1), v)


class ActionHead:
    """The action head in FP32 with its BF16 weights, over the KV cache of the language model."""

    def __init__(self, model_dir: Path, device):
        # The checkpoint names the action head's tensors expert.expert.* (its layers and final norm) and
        # expert.action_*: without the first prefix, the layers are expert.layers.<i>.
        self.t = {name.removeprefix("expert."): w.to(device).half() for name, w in original(model_dir, "expert.").items()}
        self.layers = 1 + max(int(name.split(".")[2]) for name in self.t if name.startswith("expert.layers."))
        self.device = device
        self.amax = {name: [0.0] * self.layers for name in ACTION_RANGES}

    def norm(self, x, w):
        """RMSNorm with FP32 statistics and FP16 weighting."""
        f = x.float()
        return ((f * torch.rsqrt(f.square().mean(-1, keepdim=True) + NORM_EPS)).half().float() * w.float()).half()

    def in_projection(self, x, features):
        t = self.t
        h = torch.cat([x, features.expand(x.shape[0], -1)], 1).half()
        for j, name in enumerate(("0", "3", "6")):
            h = linear(h, t[f"action_in_proj.encoder.trunk.{name}.weight"], t[f"action_in_proj.encoder.trunk.{name}.bias"])
            if j < 2:
                h = self.norm(h * torch.sigmoid(h), t[f"action_in_proj.encoder.trunk.{3 * j + 2}.weight"])
        f = h.float()
        mean = f.mean(-1, keepdim=True)
        normed = (f - mean) / torch.sqrt((f - mean).square().mean(-1, keepdim=True) + NORM_EPS)
        return (normed * t["action_in_proj.norm.weight"].float() + t["action_in_proj.norm.bias"].float()).half()

    def schedule(self, steps: int):
        """Return (2 pi f, time features [steps, 2 * frequencies], dt [steps]) of the Euler solver over t = 0..1."""
        f = torch.logspace(0, math.log10(FOURIER_MAX_FREQUENCY), steps=FOURIER_FREQUENCIES, device=self.device)
        times = torch.linspace(0.0, 1.0, steps + 1).tolist()
        features = torch.stack([torch.cat([(t * f * 2 * math.pi).sin(), (t * f * 2 * math.pi).cos()]) * math.sqrt(2) for t in times[:-1]])
        return f * 2 * math.pi, features, [b - a for a, b in zip(times, times[1:])]

    def sample(self, noise, keys: list, values: list, first_position: int, steps: int):
        """Sample the trajectories and record the activation ranges.

        Args:
            noise: Starting noise, [trajectories * waypoints, 2].
            keys: Keys of the prompt and text rows of each layer, fp32 [kv heads, rows, dim].
            values: Values of the same rows.
            first_position: Position of the first action row.
            steps: Number of Euler steps.
        """
        t, dim = self.t, keys[0].shape[-1]
        kv_heads = keys[0].shape[0]
        rope = rope_table(first_position, WAYPOINTS, dim, self.device, repeat=TRAJECTORIES)
        two_pi_f, features, dt = self.schedule(steps)
        x = noise.clone().float()
        for step in range(steps):
            arg = x[:, :, None] * two_pi_f[None, None, :]
            h = self.in_projection(torch.cat([arg.sin(), arg.cos()], 2).reshape(x.shape[0], -1) * 2 ** 0.5, features[step])
            for i in range(self.layers):
                p = f"expert.layers.{i}."
                n1 = self.norm(h, t[p + "input_layernorm.weight"]).float()
                q, k, v = (n1 @ t[p + f"self_attn.{m}_proj.weight"].float().T for m in "qkv")
                q, k, v = rotate(q.reshape(-1, QUERY_HEADS, dim), rope), rotate(k.reshape(-1, kv_heads, dim), rope), v.reshape(-1, kv_heads, dim)
                # Each trajectory attends the prompt, the text, and its own rows.
                o = torch.cat([attend(q[b:b + WAYPOINTS], torch.cat([keys[i], k[b:b + WAYPOINTS].transpose(0, 1)], 1),
                                      torch.cat([values[i], v[b:b + WAYPOINTS].transpose(0, 1)], 1))
                               for b in range(0, x.shape[0], WAYPOINTS)]).reshape(-1, QUERY_HEADS * dim)
                h = (h.float() + o @ t[p + "self_attn.o_proj.weight"].float().T).half()
                n2 = self.norm(h, t[p + "post_attention_layernorm.weight"]).float()
                u = torch.relu(n2 @ t[p + "mlp.fc1.weight"].float().T) ** 2
                h = (h.float() + u @ t[p + "mlp.fc2.weight"].float().T).half()
                for name, value in (("qkv_in", n1), ("q", q), ("k", k), ("v", v), ("o_in", o), ("fc1_in", n2), ("fc2_in", u)):
                    if not torch.isfinite(value).all():
                        raise SystemExit(f"non-finite activation in action head layer {i} ({name})")
                    self.amax[name][i] = max(self.amax[name][i], float(value.abs().max()))
            y = linear(self.norm(h, t["expert.norm.weight"]), t["action_out_proj.weight"], t["action_out_proj.bias"]).float()
            x = x + dt[step] * y
        return x


class Head:
    """The embedding table and the output head of the FP8 language model."""

    def __init__(self, lm_file: Path, device):
        with safe_open(str(lm_file), framework="pt", device="cpu") as f:
            self.embedding = f.get_tensor("embedding").to(device)
            self.weight = f.get_tensor("lm_head").to(device).view(E4M3).float()
            self.in_scale = float(f.get_tensor("lm_head.in_scale"))
            self.scale = self.in_scale * float(f.get_tensor("lm_head.weight_scale"))

    def candidates(self, hidden, count: int):
        """Return the logits and token IDs of the `count` best tokens for each row of `hidden`."""
        codes = (hidden.float() / self.in_scale).clamp(-E4M3_MAX, E4M3_MAX).to(E4M3).float()
        top = ((codes @ self.weight.T) * self.scale).topk(count, dim=1)
        return top.values, top.indices


class Drafter:
    """The drafter in FP16 with its BF16 weights.

    The context of the drafter is the output of the tapped layers of the language model, projected once per cache
    row into the KV cache of the drafter. One draft is a block of rows, the last text token and then mask tokens,
    that attends the context and itself. A selector then chooses one token per row among the best tokens of the head.
    """

    def __init__(self, path: Path, head: Head, device):
        w = {name: value.to(device) for name, value in load_file(str(path)).items()}
        used = set()

        def get(name):
            used.add(name)
            return w[name]

        self.fc = get("fc.weight").float()
        self.hidden_norm, self.final_norm = get("hidden_norm.weight"), get("norm.weight")
        self.projection = get("candidate_selector.hidden_projection.weight").half()
        self.predecessor = get("candidate_selector.predecessor_codebook").half()
        self.successor = get("candidate_selector.successor_codebook").half()
        norms = {"ln1": "input_layernorm.weight", "ln2": "post_attention_layernorm.weight", "q_norm": "self_attn.q_norm.weight",
                 "k_norm": "self_attn.k_norm.weight"}
        matrices = {"q": "self_attn.q_proj.weight", "k": "self_attn.k_proj.weight", "v": "self_attn.v_proj.weight", "o": "self_attn.o_proj.weight",
                    "gate": "mlp.gate_proj.weight", "up": "mlp.up_proj.weight", "down": "mlp.down_proj.weight",
                    "attention_conv": "attention_conv.kernel_projection.weight", "mlp_conv": "mlp_conv.kernel_projection.weight"}
        bases = {"attention_base": "attention_conv.base_kernel", "mlp_base": "mlp_conv.base_kernel"}
        count = 1 + max(int(name.split(".")[1]) for name in w if name.startswith("layers."))
        self.layers = [{**{ours: get(f"layers.{i}.{name}") for ours, name in norms.items()},
                        **{ours: get(f"layers.{i}.{name}").half() for ours, name in matrices.items()},
                        **{ours: get(f"layers.{i}.{name}").float() for ours, name in bases.items()}} for i in range(count)]
        left = sorted(set(w) - used)
        if left:
            raise SystemExit("drafter tensors not in the name map:\n  " + "\n  ".join(left))
        self.head, self.device = head, device
        self.q_heads, self.dim = QUERY_HEADS, self.layers[0]["k_norm"].shape[0]
        self.kv_heads = self.layers[0]["k"].shape[0] // self.dim
        self.hidden = head.embedding.shape[1]
        self.mask = head.embedding[MASK_TOKEN].reshape(1, -1)
        self.k = [torch.zeros(self.kv_heads, CACHE_ROWS, self.dim, device=device, dtype=torch.half) for _ in self.layers]
        self.v = [torch.zeros(self.kv_heads, CACHE_ROWS, self.dim, device=device, dtype=torch.half) for _ in self.layers]
        self.amax = {"taps": 0.0, "context": 0.0, **{name: [0.0] * count for name in DRAFTER_RANGES}}

    def see(self, name: str, x, layer: int | None = None):
        if not torch.isfinite(x).all():
            where = f"layer {layer} ({name})" if layer is not None else name
            raise SystemExit(f"non-finite activation in drafter {where}")
        value = float(x.float().abs().max())
        if layer is None:
            self.amax[name] = max(self.amax[name], value)
        else:
            self.amax[name][layer] = max(self.amax[name][layer], value)

    def publish(self, taps, start: int):
        """Add the tapped layer outputs of cache rows `start`.. to the context."""
        n, table = taps.shape[0], rope_table(start, taps.shape[0], self.dim, self.device)
        h = rmsnorm(taps.float() @ self.fc.T, self.hidden_norm).half()
        self.see("taps", taps)
        self.see("context", h)
        for i, layer in enumerate(self.layers):
            k = rotate(rmsnorm(linear(h, layer["k"]).reshape(n, self.kv_heads, self.dim), layer["k_norm"]).half().float(), table).half()
            self.k[i][:, start:start + n] = k.transpose(0, 1)
            self.v[i][:, start:start + n] = linear(h, layer["v"]).reshape(n, self.kv_heads, self.dim).transpose(0, 1)
            self.see("k", k, i)
            self.see("v", self.v[i][:, start:start + n], i)

    def convolve(self, x, coefficient, base, residual):
        """Two-tap convolution over the rows of a block, in groups of 16 channels.

        Args:
            x: fp16 [rows, hidden].
            coefficient: [rows, 2 * groups], ordered by tap and then by group.
            base: [2, hidden].
            residual: fp32 tensor that the result is added to, or None for an fp16 result.
        """
        n, groups = x.shape[0], self.hidden // 16
        c = coefficient.float().reshape(n, 2, groups).repeat_interleave(16, dim=2)
        xf = x.float()
        out = (base[0] + c[:, 0]) * xf
        out[1:] = out[1:] + (base[1] + c[1:, 1]) * xf[:-1]
        return out + residual if residual is not None else out.half()

    def hidden_rows(self, anchor: int, start: int):
        """Run one block at cache rows `start`.. and return the hidden rows of its proposals and their projection."""
        n, groups, table = BLOCK, 2 * (self.hidden // 16), rope_table(start, BLOCK, self.dim, self.device)
        x = torch.cat([self.head.embedding[anchor].reshape(1, -1), self.mask.expand(n - 1, -1)], 0).float()
        for i, layer in enumerate(self.layers):
            a = rmsnorm(x, layer["ln1"]).half()
            coefficient = linear(a, layer["attention_conv"])
            a = self.convolve(a, coefficient[:, :groups], layer["attention_base"][0], None)
            self.see("qkv_in", a, i)
            q = rotate(rmsnorm(linear(a, layer["q"]).reshape(n, self.q_heads, self.dim), layer["q_norm"]), table)
            k = rotate(rmsnorm(linear(a, layer["k"]).reshape(n, self.kv_heads, self.dim), layer["k_norm"]), table).half()
            self.k[i][:, start:start + n] = k.transpose(0, 1)        # The rows of the block. The next publish overwrites them.
            self.v[i][:, start:start + n] = linear(a, layer["v"]).reshape(n, self.kv_heads, self.dim).transpose(0, 1)
            self.see("k", k, i)
            self.see("v", self.v[i][:, start:start + n], i)
            keys, values = self.k[i][:, :start + n].float(), self.v[i][:, :start + n].float()
            q = q.permute(1, 0, 2).reshape(self.kv_heads, self.q_heads // self.kv_heads, n, self.dim)
            p = torch.softmax(torch.einsum("gqtd,gld->gqtl", q, keys) * self.dim ** -0.5, -1)
            o = torch.einsum("gqtl,gld->gqtd", p, values).reshape(self.q_heads, n, self.dim).permute(1, 0, 2).reshape(n, -1).half()
            self.see("o_in", o, i)
            x = self.convolve(linear(o, layer["o"]), coefficient[:, groups:], layer["attention_base"][1], x)
            m = rmsnorm(x, layer["ln2"]).half()
            coefficient = linear(m, layer["mlp_conv"])
            m = self.convolve(m, coefficient[:, :groups], layer["mlp_base"][0], None)
            self.see("gate_up_in", m, i)
            m = torch.nn.functional.silu(linear(m, layer["gate"]).float()).half() * linear(m, layer["up"])
            self.see("down_in", m, i)
            x = self.convolve(linear(m, layer["down"]), coefficient[:, groups:], layer["mlp_base"][1], x)
        hidden = rmsnorm(x, self.final_norm).half()[1:]
        return hidden, linear(hidden, self.projection)

    def propose(self, anchor: int, start: int) -> list:
        """Return the tokens proposed after `anchor`, which is at cache row `start`."""
        hidden, projected = self.hidden_rows(anchor, start)
        unary, candidates = self.head.candidates(hidden, CANDIDATES)
        previous, chosen = anchor, []
        for step in range(candidates.shape[0]):                   # The selector: ties go to the smaller token ID.
            code = self.predecessor[previous].float() * projected[step].float()
            score = unary[step] + self.successor[candidates[step]].float() @ code
            best = score == score.max()
            previous = int(candidates[step][best].min())
            chosen.append(previous)
        return chosen

    def write(self, taps, rows: int, tokens: list):
        """Run the draft-and-verify rounds that produce the text `tokens` after a prompt of `rows` rows.

        A proposal is kept while it equals the next token of the text. The rows that a round keeps join the context.
        """
        self.publish(taps[:rows], 0)
        known = 1                                                 # Text tokens that the rounds have produced.
        while tokens[known - 1] != END_TOKEN and known < MOST_TEXT_TOKENS and known < len(tokens):
            at = known - 1
            proposals = self.propose(tokens[at], rows + at)
            kept = 0
            for j in range(BLOCK):
                kept, known = kept + 1, known + 1
                if known == len(tokens) or tokens[known - 1] == END_TOKEN or j == BLOCK - 1 or proposals[j] != tokens[known - 1]:
                    break
            self.publish(taps[rows + at:rows + at + kept], rows + at)


def layers_of(path: Path) -> int:
    with safe_open(str(path), framework="np") as f:
        return 1 + max(int(name.split(".")[1]) for name in f.keys() if name.startswith("layers."))


def engine_checkpoint(checkpoint: Path, folder: Path):
    """Link the weight files into `folder` and add scale files with placeholder ranges.

    The engine needs the three base weight files and `action-scales.json`; drafter files are linked when present.
    The text and the states of the language model do not depend on the placeholder scales: the language model verifies
    each proposal of the drafter, and the action head runs after the states are complete.
    """
    for name in WEIGHTS[:3]:
        if not (checkpoint / name).exists():
            raise SystemExit(f"{checkpoint / name} is missing: the engine needs vision, language model, and action FP8 weight files")
        os.symlink((checkpoint / name).resolve(), folder / name)
    action = layers_of(checkpoint / WEIGHTS[2])
    (folder / ACTION_SCALES).write_text(json.dumps({"amax": {name: [E4M3_MAX] * action for name in ACTION_RANGES}}))
    if (checkpoint / WEIGHTS[3]).exists():
        os.symlink((checkpoint / WEIGHTS[3]).resolve(), folder / WEIGHTS[3])
        drafter = layers_of(checkpoint / WEIGHTS[3])
        (folder / DRAFTER_SCALES).write_text(json.dumps({"amax": {"taps": E4M3_MAX, "context": E4M3_MAX,
                                                                  **{name: [E4M3_MAX] * drafter for name in DRAFTER_RANGES}}}))


def run_engine(engine: Engine, sample: Path, index: int, device):
    """Run one sample and return its text and the states of the language model."""
    with safe_open(str(sample / "packed.safetensors"), framework="np") as f:
        ids = f.get_tensor("tokenized_data.input_ids").reshape(-1)
        patches = f.get_tensor("tokenized_data.pixel_values")
    keys, at = [], 0
    for camera, frames in enumerate(FRAMES_OF):
        count = engine.camera_patches(camera)
        for _ in range(frames):
            keys.append((index << 8) | len(keys))
            engine.put_frame(keys[-1], camera, patches[at:at + count])
            at += count
    if at != len(patches):
        raise SystemExit(f"{sample}: {len(patches)} patches, the 22 frames of a prompt have {at}")
    tokens = engine.infer(ids, keys)["tokens"]
    info = engine.states()
    if info["rows"] != len(ids) + len(tokens):
        raise SystemExit(f"{sample}: the engine holds {info['rows']} rows for a prompt of {len(ids)} rows and {len(tokens)} text tokens")

    def decoded(kind: int, layer: int):
        codes, unit = engine.read_state(kind, layer)
        return torch.from_numpy(codes).to(device).view(E4M3).float() * unit

    states = {"prompt_rows": len(ids), "tokens": tokens, "text_position": info["text_position"],
              "keys": [decoded(STATE_KEYS, layer) for layer in range(info["layers"])],
              "values": [decoded(STATE_VALUES, layer) for layer in range(info["layers"])],
              "taps": torch.from_numpy(engine.read_state(STATE_TAPS)[0]).to(device)}
    for key in keys:
        engine.drop_frame(key)
    return states


def main():
    ap = argparse.ArgumentParser(description="Measure the activation ranges of the action head and the drafter.")
    ap.add_argument("--checkpoint", type=Path, required=True, help="directory with the four FP8 weight files; the JSON files are written here")
    ap.add_argument("--model", type=Path, required=True, help="directory with the BF16 model (nvidia/Alpamayo2-Edge)")
    ap.add_argument("--samples", type=Path, required=True, help="directory with one <name>/packed.safetensors per calibration request")
    ap.add_argument("--drafter", type=Path, help="BF16 weights of the drafter (model.safetensors)")
    ap.add_argument("--steps", type=int, default=10, help="Euler steps of the action head during calibration (default: 10)")
    ap.add_argument("--library", type=Path, default=LIBRARY, help="path to libalpamayo2edge.so")
    a = ap.parse_args()
    if a.steps < 1:
        ap.error("--steps is at least 1")
    names = sorted(d.name for d in a.samples.iterdir() if (d / "packed.safetensors").exists())
    if not names:
        raise SystemExit(f"{a.samples} has no <name>/packed.safetensors")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with tempfile.TemporaryDirectory() as folder, torch.no_grad():
        engine_checkpoint(a.checkpoint, Path(folder))
        engine = Engine(folder, library=a.library)
        engine.keep_states()
        action = ActionHead(a.model, device)
        drafter = Drafter(a.drafter, Head(a.checkpoint / WEIGHTS[1], device), device) if a.drafter else None
        for index, name in enumerate(names):
            s = run_engine(engine, a.samples / name, index, device)
            text = len(s["tokens"])
            recorded = a.samples / name / "noise.npy"
            if recorded.exists():
                noise = torch.from_numpy(np.load(recorded)).to(device).float().reshape(-1, 2)
            else:
                generator = torch.Generator(device=device).manual_seed(NOISE_SEED)
                noise = torch.randn((TRAJECTORIES, WAYPOINTS, 2), generator=generator, device=device).reshape(-1, 2)
            action.sample(noise, s["keys"], s["values"], s["text_position"] + text, a.steps)
            if drafter:
                drafter.write(s["taps"], s["prompt_rows"], s["tokens"])
            print(f"{name}: {s['prompt_rows']} prompt rows, {text} text tokens", flush=True)
        engine.close()
    outputs = [(ACTION_SCALES, action.amax)] + ([(DRAFTER_SCALES, drafter.amax)] if drafter else [])
    for file, amax in outputs:                                  # the engine divides by every range: none may be 0
        unmeasured = [name for name, value in amax.items()
                      if not all(v > 0 and math.isfinite(v) for v in (value if isinstance(value, list) else [value]))]
        if unmeasured:
            raise SystemExit(f"no scale file written: the samples gave {file} no range for {', '.join(unmeasured)} "
                             "(the drafter runs only for texts of more than one token; use more samples)")
    for file, amax in outputs:
        target = a.checkpoint / file
        payload = json.dumps({"data": a.samples.resolve().name, "samples": names, "amax": amax}, indent=1) + "\n"
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{file}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
            os.replace(tmp_name, target)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        print("wrote", target, flush=True)


if __name__ == "__main__":
    main()
