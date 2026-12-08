"""Build explicit configs, then call LeRobot's unchanged training pipeline."""

import argparse
from dataclasses import fields
from datetime import datetime
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

from .experiment import read_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--common", required=True, type=Path)
    parser.add_argument("--variant", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--mode", choices=("smoke", "train"), default="smoke")
    parser.add_argument("--print-plan", action="store_true")
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("--gpu must be a nonnegative physical GPU index")
    experiment = read_experiment(args.common, args.variant, args.mode)
    experiment["dataset_root"] = str(args.dataset_root.resolve())
    experiment["gpu"] = args.gpu
    if args.print_plan:
        print(json.dumps(experiment, indent=2, ensure_ascii=False))
        return

    # CUDA selection happens before any PyTorch or LeRobot import.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if version("lerobot") != "0.6.1":
        raise RuntimeError("This project targets LeRobot 0.6.1; review APIs before upgrading")

    import torch
    from lerobot.configs.default import DatasetConfig, WandBConfig
    from lerobot.configs import FeatureType
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.scripts.lerobot_train import train
    from lerobot.utils.feature_utils import dataset_to_policy_features
    from lerobot_policy_partial_vlm_unfreeze import PartialVLMUnfreezeConfig

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU must support CUDA BF16")
    torch.set_autocast_dtype("cuda", torch.bfloat16)
    info = json.loads((args.dataset_root / "meta/info.json").read_text(encoding="utf-8"))
    if info["robot_type"] != "starai_viola" or info["fps"] != 15:
        raise ValueError("Expected starai_viola data recorded at 15 FPS")
    for key in ("action", "observation.state"):
        if info["features"][key]["shape"] != [7]:
            raise ValueError(f"Expected seven dimensions in {key}")
    if "observation.images.front" not in info["features"]:
        raise ValueError("Expected observation.images.front in the dataset")

    base = SmolVLAConfig.from_pretrained(
        experiment["pretrained_model"], revision=experiment["pretrained_revision"]
    )
    settings = {f.name: getattr(base, f.name) for f in fields(SmolVLAConfig) if f.init}
    settings.update(experiment["policy"])
    settings.update(
        pretrained_path=Path(experiment["pretrained_model"]),
        pretrained_revision=experiment["pretrained_revision"],
    )
    policy_config = PartialVLMUnfreezeConfig(**settings)
    features = dataset_to_policy_features(info["features"])
    policy_config.input_features = {
        experiment["rename_map"].get(key, key): feature
        for key, feature in features.items()
        if feature.type is not FeatureType.ACTION
    }
    run_id = f"{policy_config.variant}_{args.mode}_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
    run_dir = args.output_root.resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    policy_config.trainability_report_path = str(run_dir / "trainable_parameters.json")
    (run_dir / "experiment.json").write_text(
        json.dumps(experiment, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    environment = {
        "python": sys.version,
        "torch": torch.__version__,
        "lerobot": version("lerobot"),
        "transformers": version("transformers"),
        "accelerate": version("accelerate"),
        "gpu": torch.cuda.get_device_name(0),
        "autocast_dtype": str(torch.get_autocast_dtype("cuda")),
    }
    (run_dir / "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id=experiment["dataset_repo_id"], root=str(args.dataset_root.resolve()), video_backend="pyav"
        ),
        policy=policy_config,
        output_dir=run_dir / "training",
        rename_map=experiment["rename_map"],
        wandb=WandBConfig(enable=False),
        **experiment["training"],
    )
    print(f"Run directory: {run_dir}", flush=True)
    # The LeRobot validator also reads argv. It receives our complete config object.
    sys.argv = [sys.argv[0]]
    train(cfg)


if __name__ == "__main__":
    main()
