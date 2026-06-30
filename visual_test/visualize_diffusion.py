"""Visualize the trained diffusion checkpoint on one validation sample."""

from common_visual_infer import run_stage


if __name__ == "__main__":
    run_stage(
        stage="diffusion",
        default_config="config/diffusion_refiner.yaml",
        default_checkpoint=(
            "outputs/train_diffusion_sample_t500_bs32_lr75e5_20260624/"
            "checkpoints/diffusion_best_final.pt"
        ),
    )
