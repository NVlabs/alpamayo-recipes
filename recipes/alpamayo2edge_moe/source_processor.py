# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Edge image processing with explicit source-camera names and no navigation.

This is a versioned input adaptation: source cameras are not aliased to native
camera slots. The checkpoint tokenizer, patch packing, normalization, history
tokens, action tokens and native collator are reused unchanged.
"""

from __future__ import annotations

import re


def camera_pixel_bounds(entry):
    """Cosmos3-Edge's larger forward-camera budget, with source identities preserved.

    These are budgets, not aliases to native camera slots or assertions that the
    source optics equal Edge's rig. Explicit per-frame reviewed overrides win.
    """
    if "pixel_bounds" in entry:
        return entry["pixel_bounds"]
    camera = entry["physical_camera_id"]
    forward = camera in {
        "cam01",
        "cam03",
        "multisense_left",
        "multisense_right",
        "front",
        "CAMERA_LEFT_FRONT",
        "CAMERA_RIGHT_FRONT",
    } or camera.startswith("forward_")
    return [163840, 196608] if forward else [81920, 98304]


def build_messages(data, model_config, *, generation=False, reasoning=True):
    from alpamayo2_edge.chat_template import DEFAULT_SYSTEM_PROMPT

    from .camera_identity import frame_identity, view_label

    anchor = data["anchor_timestamp_us"]
    if any(data.get(k) not in (None, "", False) for k in ("nav", "nav_text", "navigation")):
        raise ValueError("Navigation is disabled")
    entries = data["source_images"]
    if not entries:
        raise ValueError("At least one observed camera image is required")
    entries = sorted(entries, key=frame_identity)
    content, previous, seen, names = [], None, set(), {}
    for entry in entries:
        timestamp = entry["capture_timestamp_us"]
        if type(timestamp) is not int or timestamp > anchor:
            raise ValueError("Camera observations must be at or before the anchor")
        identity = frame_identity(entry)
        if identity in seen:
            raise ValueError("Repeated physical capture/view is not an additional observation")
        seen.add(identity)
        name = view_label(entry)
        if (
            not isinstance(name, str)
            or not name.strip()
            or len(name) > 180
            or any(x in name for x in ("<|", "\n", "\r"))
        ):
            raise ValueError("Invalid source-camera display name")
        camera_view = identity[:2]
        if camera_view in names and names[camera_view] != name:
            raise ValueError("A camera view must have one stable display name")
        names[camera_view] = name
        if previous != camera_view:
            content.append({"type": "text", "text": name + ": "})
        content.append({"type": "text", "text": f"<t={(timestamp - anchor) / 1e6:z.1f}s>"})
        content.append(
            {"type": "image", "image": entry["image"], "pixel_bounds": camera_pixel_bounds(entry)}
        )
        previous = camera_view
    content.extend(
        [
            {
                "type": "text",
                "text": "\n<|traj_history_start|>"
                + "<|traj_history|>" * model_config.tokens_per_history_traj
                + "<|traj_history_end|>\n",
            },
            {
                "type": "text",
                "text": "Your task: "
                + (
                    "output the chain-of-thought reasoning of the driving process, then "
                    if reasoning
                    else ""
                )
                + "output the future trajectory.",
            },
        ]
    )
    messages = [
        {"role": "system", "content": [{"type": "text", "text": DEFAULT_SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ]
    if not generation:
        cot = data.get("cot", "")
        if reasoning and (not isinstance(cot, str) or not cot.strip()):
            raise ValueError("Reasoning SFT requires an exactly aligned accepted CoC label")
        if reasoning and ("<|" in cot or re.search(r"<i\d+>", cot)):
            raise ValueError("CoC text contains reserved conversation/vision/action tokens")
        answer = (
            (cot.strip() + "\n" if reasoning else "")
            + "<|traj_future_start|>"
            + "<|traj_future|>" * model_config.tokens_per_future_traj
            + "<|traj_future_end|>"
        )
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return messages


class ExpandedEdgeProcessor:
    def __init__(self, model_config, max_tokens=32768):
        from alpamayo2edge_sft.processor import Alpamayo2EdgeProcessor

        self.native = Alpamayo2EdgeProcessor(model_config)
        self.model_config = model_config
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("A positive explicit token budget is required")
        self.max_tokens = max_tokens
        if model_config.tokens_per_history_traj != 57 or model_config.tokens_per_future_traj != 128:
            raise ValueError(
                "Expanded protocol requires native 20-history/64-future pose token lengths"
            )

    def preprocess(self, *, data, generation_mode=False, reasoning=True):
        import torch
        from alpamayo2edge_sft.processor import normalize_image_patches
        from torchvision.transforms.functional import InterpolationMode, resize
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

        messages = build_messages(
            data, self.model_config, generation=generation_mode, reasoning=reasoning
        )
        processor = self.native.processor
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=generation_mode,
            add_vision_id=False,
            continue_final_message=False,
            enable_thinking=False,
        )
        image_processor = processor.image_processor
        images = []
        for message in messages:
            for item in message["content"]:
                if item["type"] != "image":
                    continue
                frame = item["image"]
                if (
                    frame.dtype != torch.uint8
                    or frame.device.type != "cpu"
                    or frame.ndim != 3
                    or frame.shape[0] != 3
                ):
                    raise ValueError("Camera frames must be CPU uint8 RGB CHW tensors")
                bounds = item["pixel_bounds"]
                if (
                    len(bounds) != 2
                    or any(type(v) is not int or v <= 0 for v in bounds)
                    or bounds[0] > bounds[1]
                ):
                    raise ValueError("Invalid camera pixel bounds")
                height, width = smart_resize(
                    *frame.shape[-2:],
                    factor=image_processor.patch_size * image_processor.merge_size,
                    min_pixels=bounds[0],
                    max_pixels=bounds[1],
                )
                images.append(
                    resize(frame, [height, width], interpolation=InterpolationMode.BICUBIC)
                )
        tokens = dict(
            processor(
                text=text,
                images=images,
                padding=False,
                return_tensors="pt",
                return_mm_token_type_ids=True,
                do_resize=False,
                do_rescale=False,
                do_normalize=False,
            )
        )
        if tokens["input_ids"].shape[-1] > self.max_tokens:
            raise ValueError(
                "All-camera sample exceeds token budget; no camera or token was silently truncated"
            )
        tokens["pixel_values"] = normalize_image_patches(tokens["pixel_values"], image_processor)
        tokens["_label_components"] = ["assistant"] if reasoning else ["traj_future"]
        tokens["_generation_mode"] = generation_mode
        return tokens


def get_preprocess_data_fn_from_model_config(
    model_config, generation_mode=False, reasoning=True, max_tokens=32768
):
    from functools import partial

    return partial(
        ExpandedEdgeProcessor(model_config, max_tokens=max_tokens).preprocess,
        generation_mode=generation_mode,
        reasoning=reasoning,
    )
