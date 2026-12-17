"""
Attention Analysis Listing.
"""

# pylint: disable=duplicate-code, unused-argument, too-many-locals


from pathlib import Path

from core_utils.llm.attention import plot_attention_heatmap

try:
    import torch
except ImportError:
    print('Library "torch" not installed. Failed to import.')

try:
    from transformers import AutoModel, AutoTokenizer
except ImportError:
    print('Library "transformers" not installed. Failed to import.')


def find_strongest_context_per_token(
    matrix: torch.Tensor,
    tokens: list[str],
) -> None:
    """
    Demonstrates how to query the attention matrix:
    For each word, find which single token it attends to the most.
    """

    # For each row (query), find the column (key) with the maximum weight
    max_indices = torch.argmax(matrix, dim=-1).tolist()

    for q_idx, k_idx in enumerate(max_indices):
        query_word = tokens[q_idx]
        key_word = tokens[k_idx]
        weight = matrix[q_idx, k_idx].item()
        print(
            (f"'{query_word}' (idx {q_idx}) attends most to ->"),
            (f"'{key_word}' (idx {k_idx}) [weight={weight:.3f}]"),
        )
    print()


def main() -> None:
    """
    Entrypoint for the listing.
    """

    sample_text = "The cat sat on the mat because it was tired."

    # 1. Load model and set attention to eager
    model_name = "bert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(
        model_name, dtype=torch.float32
    ).eval()  # type: ignore[call-arg]
    set_eager = getattr(model, "set_attn_implementation", None)
    if set_eager is not None:
        set_eager("eager")

    # 2. Tokenize input and compare token representations
    inputs = tokenizer(sample_text, return_tensors="pt", truncation=True, max_length=120)
    token_ids = inputs["input_ids"][0].detach().cpu().tolist()
    tokens = tokenizer.convert_ids_to_tokens(token_ids)

    print(f"Text: '{sample_text}'")
    print(f"Token count: {len(tokens)}\n")

    # 3. Extract attention weights
    # If model is encoder-decoder, we read from encoder; otherwise from the model itself
    attention_model = model.get_encoder() if model.config.is_encoder_decoder else model

    with torch.no_grad():
        outputs = attention_model(**inputs, output_attentions=True, return_dict=True)

    # 4. Explore outputs.attentions structure
    # outputs.attentions is a tuple of length num_layers (one tensor per transformer layer).
    # Each tensor has shape [batch_size, num_heads, seq_len, seq_len]:
    #   - num_heads: number of independent attention heads in each layer;
    #     each head learns its own [seq_len, seq_len] token-to-token relations.
    num_layers = len(outputs.attentions)
    first_layer_shape = list(outputs.attentions[0].shape)
    num_heads = outputs.attentions[0].shape[1]
    print(f"Number of layers in outputs.attentions: {num_layers}")
    print(f"Shape of layer 0 attention tensor [batch, num_heads, seq, seq]: {first_layer_shape}")
    print(f"Number of attention heads per layer (num_heads): {num_heads}\n")

    layer_idx = 0
    head_idx = 0
    attention_matrix = outputs.attentions[layer_idx][0, head_idx].detach().cpu()

    # 5. Verify matrix properties
    print(f"Matrix shape: {list(attention_matrix.shape)}")
    row_sums = attention_matrix.sum(dim=-1)
    print(f"Row sums (should be ~1.0): {row_sums[:3].tolist()} ...\n")

    # 6. Analyze link strengths
    find_strongest_context_per_token(attention_matrix, tokens)

    # 7. Plot heatmap
    heatmap_path = plot_attention_heatmap(
        matrix=attention_matrix,
        tokens=tokens,
        layer=layer_idx,
        head=head_idx,
        destination=Path("attention_heatmap.png"),
    )
    print(f"Saved plot: {heatmap_path}")


# TASKS


# Task 1:
def check_attention_normalization(matrix: torch.Tensor, tolerance: float = 1e-4) -> bool:
    """
    Verify that all rows in a square attention matrix sum to approximately 1.0 (softmax property).

    Args:
        matrix (torch.Tensor): Square attention matrix of shape [seq_len, seq_len].
        tolerance (float): Allowed floating point deviation from 1.0.

    Returns:
        bool: True if every row sums to 1.0 within tolerance, False otherwise.
    """
    # student implementation goes here
    raise NotImplementedError


# Function calls with expected result:
# check_attention_normalization(torch.tensor([[0.6, 0.4], [0.1, 0.9]])) -> True
# check_attention_normalization(torch.tensor([[0.5, 0.2], [0.1, 0.9]])) -> False


# Task 2:
def get_most_attended_token_idx(matrix: torch.Tensor, query_idx: int) -> int:
    """
    For a given query token index, find the key token index that receives the highest attention.

    Args:
        matrix (torch.Tensor): Square attention matrix of shape [seq_len, seq_len].
        query_idx (int): Row index corresponding to the query token.

    Returns:
        int: Column index of the key token with the maximum attention weight.
    """
    # student implementation goes here
    raise NotImplementedError


# Function calls with expected result:
# get_most_attended_token_idx(torch.tensor([[0.1, 0.9], [0.7, 0.3]]), query_idx=0) -> 1
# get_most_attended_token_idx(torch.tensor([[0.1, 0.9], [0.7, 0.3]]), query_idx=1) -> 0


# Task 3:
def get_diagonal_self_attention(matrix: torch.Tensor) -> list[float]:
    """
    Extract the attention weights that tokens pay to themselves (the diagonal elements),
    rounded to 3 decimal places.

    Args:
        matrix (torch.Tensor): Square attention matrix of shape [seq_len, seq_len].

    Returns:
        list[float]: Diagonal values of the attention matrix.
    """
    # student implementation goes here
    raise NotImplementedError


# Function calls with expected result:
# get_diagonal_self_attention(torch.tensor([[0.7, 0.3], [0.2, 0.8]])) -> [0.7, 0.8]
# get_diagonal_self_attention(torch.tensor([[0.5555, 0.4445], [0.1, 0.9]])) -> [0.555, 0.9]


# Task 4:
def get_top_attention_pairs(matrix: torch.Tensor, top_k: int = 3) -> list[tuple[int, int, float]]:
    """
    Find the top_k strongest (query_idx, key_idx, weight) connections across
    the entire 2D attention matrix.

    Results must be sorted by attention weight in descending order. Ties must
    be broken by smaller query_idx first, then smaller key_idx.

    Args:
        matrix (torch.Tensor): Square attention matrix of shape [seq_len, seq_len].
        top_k (int): Number of strongest pairs to return.

    Returns:
        list[tuple[int, int, float]]: Top pairs as (query_idx, key_idx, weight).
    """
    # student implementation goes here
    raise NotImplementedError


# Function calls with expected result:
# get_top_attention_pairs(
#     torch.tensor([[0.25, 0.75], [0.625, 0.375]]),
#     top_k=2,
# ) -> [(0, 1, 0.75), (1, 0, 0.625)]
# get_top_attention_pairs(
#     torch.tensor([
#         [0.25, 0.75, 0.0],
#         [0.5, 0.5, 0.0],
#         [0.125, 0.375, 0.5],
#     ]),
#     top_k=3,
# ) -> [(0, 1, 0.75), (1, 0, 0.5), (1, 1, 0.5)]
# get_top_attention_pairs(
#     torch.tensor([
#         [0.25, 0.75, 0.0],
#         [0.5, 0.5, 0.0],
#         [0.125, 0.375, 0.5],
#     ]),
#     top_k=4,
# ) -> [(0, 1, 0.75), (1, 0, 0.5), (1, 1, 0.5), (2, 2, 0.5)]


if __name__ == "__main__":
    main()
