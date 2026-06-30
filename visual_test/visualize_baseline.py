"""Visualize the trained baseline checkpoint on one validation sample."""

from common_visual_infer import run_stage


if __name__ == "__main__":
    run_stage(
        stage="baseline",
        default_config="config/baseline_cross_modal_resnet34_fpn.yaml",
        default_checkpoint=(
            "outputs/train_baseline_cross_modal_resnet34_fpn/"
            "checkpoints/baseline_best_final.pt"
        ),
    )
