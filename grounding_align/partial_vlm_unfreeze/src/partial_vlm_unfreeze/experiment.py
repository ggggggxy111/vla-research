"""Read experiment JSON files without importing PyTorch or starting training."""

import json
from pathlib import Path


def read_experiment(common_path, variant_path, mode):
    common = json.loads(Path(common_path).read_text(encoding="utf-8"))
    variant = json.loads(Path(variant_path).read_text(encoding="utf-8"))
    if common.get("schema_version") != 1:
        raise ValueError("Expected schema_version 1")
    expected = {"variant", "text_top_k", "train_connector", "vision_top_k", "vlm_lr_scale"}
    if set(variant) != expected:
        raise ValueError(f"Variant keys must be exactly {sorted(expected)}")
    if variant["variant"] not in {"baseline", "b1", "b2"}:
        raise ValueError("Unknown variant")
    for key in ("text_top_k", "vision_top_k"):
        if type(variant[key]) is not int or variant[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if type(variant["train_connector"]) is not bool:
        raise ValueError("train_connector must be a boolean")
    if not 0 < variant["vlm_lr_scale"] <= 1:
        raise ValueError("vlm_lr_scale must be in (0, 1]")
    if mode not in {"smoke", "train"}:
        raise ValueError("mode must be smoke or train")
    policy = {**common["policy"], **variant}
    # These fields are derived by the policy config and cannot conflict in JSON.
    if {"train_expert_only", "freeze_vision_encoder"} & common["policy"].keys():
        raise ValueError("Set the layer scope in the variant file instead of upstream freeze flags")
    training = dict(common["training"])
    if mode == "smoke":
        training.update(steps=100, num_workers=0, save_freq=100)
    return {**common, "policy": policy, "training": training, "mode": mode}
