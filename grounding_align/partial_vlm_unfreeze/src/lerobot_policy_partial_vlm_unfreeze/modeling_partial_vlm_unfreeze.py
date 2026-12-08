"""Keep SmolVLA forward/actions intact and explicitly own fine-tuning scope."""

import json
import logging
from pathlib import Path

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from .configuration_partial_vlm_unfreeze import PartialVLMUnfreezeConfig


class PartialVLMUnfreezePolicy(SmolVLAPolicy):
    config_class = PartialVLMUnfreezeConfig
    name = "partial_vlm_unfreeze"

    def __init__(self, config: PartialVLMUnfreezeConfig, **kwargs):
        super().__init__(config, **kwargs)
        self._apply_training_scope()

    def _selected_modules(self):
        vlm = self.model.vlm_with_expert.get_vlm_model()
        text_layers = vlm.text_model.layers
        vision_layers = vlm.vision_model.encoder.layers
        if self.config.text_top_k > len(text_layers):
            raise ValueError("text_top_k exceeds the number of retained text layers")
        if self.config.vision_top_k > len(vision_layers):
            raise ValueError("vision_top_k exceeds the number of vision layers")
        modules = []
        if self.config.text_top_k:
            modules.extend(text_layers[-self.config.text_top_k :])
        if self.config.train_connector:
            modules.append(vlm.connector)
        if self.config.vision_top_k:
            modules.extend(vision_layers[-self.config.vision_top_k :])
        return modules

    def _apply_training_scope(self):
        if self.config.variant == "baseline":
            return
        # Override upstream's coarse VLM training scope on this instance only.
        self.model.vlm_with_expert.vlm.requires_grad_(False)
        for module in self._selected_modules():
            module.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        if mode and self.config.variant != "baseline":
            self.model.vlm_with_expert.vlm.eval()
            for module in self._selected_modules():
                module.train(True)
        return self

    def get_optim_params(self):
        if self.config.variant == "baseline":
            self._write_report([])
            return super().get_optim_params()

        expert, vlm = [], []
        for name, parameter in self.named_parameters():
            if parameter.requires_grad:
                group = vlm if name.startswith("model.vlm_with_expert.vlm.") else expert
                group.append(parameter)
        if not expert or not vlm:
            raise RuntimeError("Expected nonempty expert and selected VLM parameter groups")
        groups = [
            {"params": expert, "lr": self.config.optimizer_lr, "name": "action_and_state"},
            {
                "params": vlm,
                "lr": self.config.optimizer_lr * self.config.vlm_lr_scale,
                "name": "selected_vlm",
            },
        ]
        self._write_report(groups)
        return groups

    def _write_report(self, groups):
        parameters = [
            {
                "name": name,
                "numel": p.numel(),
                "dtype": str(p.dtype),
                "requires_grad": p.requires_grad,
            }
            for name, p in self.named_parameters()
        ]
        report = {
            "variant": self.config.variant,
            "trainable_parameters": sum(p["numel"] for p in parameters if p["requires_grad"]),
            "total_parameters": sum(p["numel"] for p in parameters),
            "optimizer_groups": [
                {"name": g["name"], "peak_lr": g["lr"], "numel": sum(p.numel() for p in g["params"])}
                for g in groups
            ],
            "parameters": parameters,
        }
        logging.info("%s trainable parameters: %s", self.config.variant, report["trainable_parameters"])
        if self.config.trainability_report_path:
            path = Path(self.config.trainability_report_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
