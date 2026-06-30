"""Visualize the trained joint checkpoint on one validation sample."""

from common_visual_infer import run_stage


if __name__ == "__main__":
    run_stage(
        stage="joint",
        default_config="config/joint.yaml",
        default_checkpoint=(
            "outputs/train_joint_sample_t500_fp32_bs16_lr25e6_20260624/"
            "checkpoints/joint_final.pt"
        ),
    )
