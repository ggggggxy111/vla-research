"""CPU integration checks with a tiny SmolVLA-shaped model, without downloads."""

import unittest
import tempfile
from unittest.mock import patch

try:
    import torch
    from torch import nn
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class
    from lerobot_policy_partial_vlm_unfreeze.configuration_partial_vlm_unfreeze import PartialVLMUnfreezeConfig
    from lerobot_policy_partial_vlm_unfreeze.modeling_partial_vlm_unfreeze import PartialVLMUnfreezePolicy
    DEPENDENCIES_AVAILABLE = True
except ImportError:
    DEPENDENCIES_AVAILABLE = False


@unittest.skipUnless(DEPENDENCIES_AVAILABLE, "Requires the LeRobot training environment")
class PolicyTests(unittest.TestCase):
    def test_official_factory_and_config_round_trip(self):
        self.assertIs(get_policy_class("partial_vlm_unfreeze"), PartialVLMUnfreezePolicy)
        config = PartialVLMUnfreezeConfig(variant="b1", text_top_k=2)
        with tempfile.TemporaryDirectory() as directory:
            config.save_pretrained(directory)
            loaded = PreTrainedConfig.from_pretrained(directory)
        self.assertEqual(loaded.type, "partial_vlm_unfreeze")
        self.assertEqual(loaded.text_top_k, 2)
        self.assertFalse(loaded.train_expert_only)
        self.assertTrue(loaded.freeze_vision_encoder)

    def make_policy(self, **settings):
        config = PartialVLMUnfreezeConfig(**settings)

        def initialize(instance, config, **kwargs):
            nn.Module.__init__(instance)
            instance.config = config
            vlm = nn.Module()
            vlm.text_model = nn.Module()
            vlm.text_model.layers = nn.ModuleList([nn.Linear(2, 2) for _ in range(6)])
            vlm.text_model.norm = nn.LayerNorm(2)
            vlm.connector = nn.Linear(2, 2)
            vlm.vision_model = nn.Module()
            vlm.vision_model.encoder = nn.Module()
            vlm.vision_model.encoder.layers = nn.ModuleList([nn.Linear(2, 2) for _ in range(4)])
            container = nn.Module()
            container.vlm = nn.Module()
            container.vlm.model = vlm
            container.get_vlm_model = lambda: vlm
            container.lm_expert = nn.Linear(2, 2)
            instance.model = nn.Module()
            instance.model.vlm_with_expert = container

        with patch.object(SmolVLAPolicy, "__init__", initialize):
            return PartialVLMUnfreezePolicy(config)

    def test_b1_scope_modes_and_learning_rate_ratio(self):
        policy = self.make_policy(variant="b1", text_top_k=2)
        policy.train()
        vlm = policy.model.vlm_with_expert.get_vlm_model()
        self.assertFalse(vlm.text_model.layers[3].weight.requires_grad)
        self.assertTrue(vlm.text_model.layers[4].weight.requires_grad)
        self.assertTrue(vlm.text_model.layers[5].training)
        self.assertFalse(vlm.connector.training)
        self.assertFalse(vlm.text_model.norm.weight.requires_grad)
        groups = policy.get_optim_params()
        optimizer = policy.config.get_optimizer_preset().build(groups)
        scheduler = policy.config.get_scheduler_preset().build(optimizer, 80000)
        for step in (0, 1000, 40000, 80000):
            for group, base_lr, scale in zip(optimizer.param_groups, scheduler.base_lrs, scheduler.lr_lambdas):
                group["lr"] = base_lr * scale(step)
            self.assertAlmostEqual(optimizer.param_groups[1]["lr"] / optimizer.param_groups[0]["lr"], 0.1)
        policy.eval()
        self.assertFalse(vlm.text_model.layers[5].training)

    def test_b2_scope_has_connector_and_only_top_vision_layers(self):
        policy = self.make_policy(variant="b2", text_top_k=4, train_connector=True, vision_top_k=2)
        vlm = policy.model.vlm_with_expert.get_vlm_model()
        self.assertTrue(vlm.connector.weight.requires_grad)
        self.assertFalse(vlm.vision_model.encoder.layers[1].weight.requires_grad)
        self.assertTrue(vlm.vision_model.encoder.layers[2].weight.requires_grad)
        self.assertFalse(vlm.text_model.layers[1].weight.requires_grad)


if __name__ == "__main__":
    unittest.main()
