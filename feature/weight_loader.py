import torch
from collections import OrderedDict


def load_resnet34_state_dict(weight_path: str) -> OrderedDict:
    """Load and clean a ResNet34 pretrained weight file.

    Handles these checkpoint formats automatically:
        - Plain state_dict (OrderedDict of parameter tensors)
        - checkpoint["state_dict"]
        - checkpoint["model"]

    Strips "module." prefix if present (from DataParallel-wrapped checkpoints).

    Args:
        weight_path: Path to the .bin / .pth / .pth.tar weight file.

    Returns:
        Cleaned state_dict (OrderedDict).
    """
    checkpoint = torch.load(weight_path, map_location='cpu', weights_only=False)

    # --- Detect format ---
    if isinstance(checkpoint, (OrderedDict, dict)):
        # Could be plain state_dict, or a checkpoint dict with extra keys
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
    else:
        raise TypeError(
            f"Unsupported checkpoint type: {type(checkpoint)}. "
            f"Expected dict or OrderedDict."
        )

    # --- Strip "module." prefix (from DataParallel wrappers) ---
    cleaned = OrderedDict()
    for k, v in state_dict.items():
        if k.startswith('module.'):
            k = k[7:]   # len('module.') == 7
        cleaned[k] = v

    if not cleaned:
        raise ValueError(f"No parameters found in {weight_path}")

    return cleaned


def print_resnet34_state_dict_info(state_dict: OrderedDict):
    """Print a summary of a ResNet34 state_dict for sanity checking.

    Prints:
        1. Total number of keys.
        2. Whether 'conv1.weight' exists, and its shape if so.
        3. The first 10 keys.
    """
    keys = list(state_dict.keys())
    n = len(keys)

    print("=== ResNet34 state_dict info ===")
    print(f"Total keys: {n}")

    # conv1 check
    if 'conv1.weight' in state_dict:
        shape = tuple(state_dict['conv1.weight'].shape)
        print(f"conv1.weight: exists, shape = {shape}")
    else:
        print("conv1.weight: NOT FOUND")

    # First 10 keys
    print(f"\nFirst {min(10, n)} keys:")
    for k in keys[:10]:
        v = state_dict[k]
        shape_str = f"  shape={tuple(v.shape)}" if hasattr(v, 'shape') else ''
        print(f"  {k}{shape_str}")