"""Reuse the same normalization, tokenization and action processors as SmolVLA."""

from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors


def make_partial_vlm_unfreeze_pre_post_processors(config, dataset_stats=None):
    return make_smolvla_pre_post_processors(config, dataset_stats=dataset_stats)
