"""Saved policy configuration, including the exact VLM training scope."""

from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig


@PreTrainedConfig.register_subclass("partial_vlm_unfreeze")
@dataclass
class PartialVLMUnfreezeConfig(SmolVLAConfig):
    variant: str = "baseline"
    text_top_k: int = 0
    train_connector: bool = False
    vision_top_k: int = 0
    vlm_lr_scale: float = 0.1
    trainability_report_path: str | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.variant not in {"baseline", "b1", "b2"}:
            raise ValueError(f"Unknown variant: {self.variant}")
        if self.text_top_k < 0 or self.vision_top_k < 0:
            raise ValueError("Unfrozen layer counts must be non-negative")
        if not 0 < self.vlm_lr_scale <= 1:
            raise ValueError("vlm_lr_scale must be in (0, 1]")
        if self.variant == "baseline" and (
            self.text_top_k or self.vision_top_k or self.train_connector
        ):
            raise ValueError("baseline requires a fully frozen VLM")
        if self.variant != "baseline" and not (
            self.text_top_k or self.vision_top_k or self.train_connector
        ):
            raise ValueError("A selective variant must unfreeze at least one VLM module")

        # These upstream flags agree with the selected training scope.
        # The policy implements the finer layer selection explicitly.
        self.train_expert_only = self.variant == "baseline"
        self.freeze_vision_encoder = self.vision_top_k == 0
