"""Export a custom training checkpoint as a regular SmolVLA inference folder."""

import argparse
from dataclasses import fields
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="The pretrained_model directory")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    for name in ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
        if not (args.checkpoint / name).is_file():
            parser.error(f"Missing {name} in checkpoint")

    import lerobot_policy_partial_vlm_unfreeze
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    config = PreTrainedConfig.from_pretrained(args.checkpoint)
    if config.type != "partial_vlm_unfreeze":
        parser.error("Expected a partial_vlm_unfreeze checkpoint")
    base_config = SmolVLAConfig(**{f.name: getattr(config, f.name) for f in fields(SmolVLAConfig) if f.init})
    base_config.pretrained_path = None
    base_config.pretrained_revision = None
    base_config.train_expert_only = True
    base_config.freeze_vision_encoder = True
    shutil.copytree(args.checkpoint, args.output)
    shutil.copy2(args.checkpoint / "config.json", args.output / "training_policy_config.json")
    base_config.save_pretrained(args.output)
    metadata = {
        "source_checkpoint": str(args.checkpoint.resolve()),
        "variant": config.variant,
        "weights": "Copied byte-for-byte; only the inference config type was converted to smolvla",
    }
    (args.output / "export_info.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Exported inference directory: {args.output}")


if __name__ == "__main__":
    main()
