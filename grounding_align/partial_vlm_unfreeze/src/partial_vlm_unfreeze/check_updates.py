"""Compare parameter changes against the exact pinned starting checkpoint."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path, help="pretrained_model directory")
    args = parser.parse_args()
    experiment = json.loads((args.run / "experiment.json").read_text(encoding="utf-8"))
    report = json.loads((args.run / "trainable_parameters.json").read_text(encoding="utf-8"))

    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    base = hf_hub_download(
        repo_id=experiment["pretrained_model"],
        filename="model.safetensors",
        revision=experiment["pretrained_revision"],
    )
    summary = {"updated_trainable": [], "unchanged_trainable": [], "changed_frozen": []}
    with safe_open(base, framework="pt", device="cpu") as original:
        with safe_open(args.checkpoint / "model.safetensors", framework="pt", device="cpu") as current:
            for parameter in report["parameters"]:
                name = parameter["name"]
                before, after = original.get_tensor(name), current.get_tensor(name)
                if before.shape != after.shape:
                    raise ValueError(f"Shape mismatch in {name}")
                changed = not torch.equal(before, after)
                if parameter["requires_grad"]:
                    key = "updated_trainable" if changed else "unchanged_trainable"
                    summary[key].append(name)
                elif changed:
                    summary["changed_frozen"].append(name)
    print(json.dumps(summary, indent=2))
    if summary["changed_frozen"]:
        raise RuntimeError("Frozen parameters changed; investigate before interpreting this run")
    if not summary["updated_trainable"]:
        raise RuntimeError("No trainable weights changed")
    if experiment["policy"]["variant"] != "baseline" and not any(
        name.startswith("model.vlm_with_expert.vlm.") for name in summary["updated_trainable"]
    ):
        raise RuntimeError("No selected VLM weights changed")


if __name__ == "__main__":
    main()
