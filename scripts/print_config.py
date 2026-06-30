"""Load, validate, print, and save a merged configuration.

Usage:
    python scripts/print_config.py
    python scripts/print_config.py --experiment.name my_run --train.batch_size 4
    python scripts/print_config.py --config config/diffusion_refiner.yaml
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from utils.config import build_config, save_config, print_config, ConfigError


def main():
    # Parse --config <path> from CLI, default to baseline_hourglass
    config_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cli_overrides = []

    # Simple parsing: extract --config first, pass rest as overrides
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--config" and i + 1 < len(args):
            config_path = args[i + 1]
            i += 2
        else:
            cli_overrides.append(args[i])
            i += 1

    # Resolve relative path
    if not os.path.isabs(config_path):
        config_path = os.path.join(_project_root, config_path)

    print("=" * 55)
    print("Config Printer")
    print("=" * 55)
    print(f"Config file: {config_path}")
    if cli_overrides:
        print(f"CLI overrides: {' '.join(cli_overrides)}")

    # Build
    try:
        cfg = build_config(config_path, cli_args=cli_overrides or None)
    except ConfigError as e:
        print(f"\n  *** VALIDATION FAILED ***")
        print(f"  {e}")
        sys.exit(1)
    except FileNotFoundError as e:
        print(f"\n  *** FILE NOT FOUND ***")
        print(f"  {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n  *** ERROR ***")
        print(f"  {type(e).__name__}: {e}")
        sys.exit(1)

    # Print
    print(f"\n{'─' * 55}")
    print("Merged configuration")
    print(f"{'─' * 55}")
    print_config(cfg)

    # Save
    out_dir = os.path.join(
        _project_root, cfg.experiment.output_dir, cfg.experiment.name
    )
    save_path = os.path.join(out_dir, "config_used.yaml")
    save_config(cfg, save_path)
    print(f"\n{'─' * 55}")
    print(f"Saved to: {save_path}")
    print(f"{'=' * 55}")


if __name__ == '__main__':
    main()
