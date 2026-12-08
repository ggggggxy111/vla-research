"""Resume through LeRobot CLI arguments and the saved custom policy config."""


def main():
    import torch
    import lerobot_policy_partial_vlm_unfreeze  # Register saved policy type before parsing.
    from lerobot.scripts.lerobot_train import main as lerobot_main

    torch.set_autocast_dtype("cuda", torch.bfloat16)
    lerobot_main()


if __name__ == "__main__":
    main()
