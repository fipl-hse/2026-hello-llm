"""
Transformer Architecture Listing.
"""

# pylint: disable=unused-argument

try:
    import torch
except ImportError:
    print('Library "torch" not installed. Failed to import.')

try:
    from transformers import AutoModel
except ImportError:
    print('Library "transformers" not installed. Failed to import.')


def main() -> None:
    """
    Entrypoint for the listing.
    """

    model_name = "bert-base-uncased"

    # 1. Load model
    model = AutoModel.from_pretrained(model_name, dtype=torch.float32)  # type: ignore[call-arg]
    model.eval()

    # 2. Inspect top-level parts of the model
    for name, module in model.named_children():
        print(f"{name}: {type(module).__name__}")

    # 3. Walk the module tree
    for name, module in model.named_modules():
        if "encoder.layer." in name and not name.startswith("encoder.layer.0"):
            continue
        if name:
            print(f"{name}: {type(module).__name__}")

    # 4. Count transformer blocks
    blocks = model.encoder.layer
    print(f"\nNumber of transformer blocks: {len(blocks)}")

    # 5. Inspect one transformer block
    block = blocks[0]
    print(f"\nBlock 0 ({type(block).__name__}):")
    print(block)


# TASKS


# Task 1:
def get_child_types(module: torch.nn.Module) -> dict[str, str]:
    """
    Return a mapping from direct child module names to their class names.

    Args:
        module (torch.nn.Module): Target module.

    Returns:
        dict[str, str]: Dict of {child_name: class_name}.
    """
    # student implementation goes here
    raise NotImplementedError


# Function calls with expected result:
# get_child_types(torch.nn.Sequential(torch.nn.Linear(4, 2))) -> {"0": "Linear"}
# get_child_types(torch.nn.ReLU()) -> {}


# Task 2:
def count_linear_layers(module: torch.nn.Module) -> int:
    """
    Count how many torch.nn.Linear layers exist inside a module.

    Args:
        module (torch.nn.Module): Root module to traverse.

    Returns:
        int: Number of nn.Linear submodules.
    """
    # student implementation goes here
    raise NotImplementedError


# Function calls with expected result:
# count_linear_layers(torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU())) -> 1
# count_linear_layers(torch.nn.ReLU()) -> 0


# Task 3:
def get_unique_layer_types(module: torch.nn.Module) -> list[str]:
    """
    Collect a sorted list of unique module class names in the module tree.

    Args:
        module (torch.nn.Module): Root module to traverse.

    Returns:
        list[str]: Sorted unique class names.
    """
    # student implementation goes here
    raise NotImplementedError


# Function calls with expected result:
# get_unique_layer_types(torch.nn.ReLU()) -> ["ReLU"]
# get_unique_layer_types(torch.nn.ModuleList([torch.nn.ReLU()])) -> ["ModuleList", "ReLU"]


# Task 4:
def calculate_ffn_expansion_ratio(hidden_size: int, intermediate_size: int) -> float:
    """
    Calculate the expansion ratio of the Feed-Forward Network layer.

    Args:
        hidden_size (int): Hidden dimension.
        intermediate_size (int): Intermediate FFN dimension.

    Returns:
        float: Expansion ratio (intermediate_size / hidden_size).
    """
    # student implementation goes here
    raise NotImplementedError


# Function calls with expected result:
# calculate_ffn_expansion_ratio(768, 3072) -> 4.0
# calculate_ffn_expansion_ratio(4096, 14336) -> 3.5


if __name__ == "__main__":
    main()
