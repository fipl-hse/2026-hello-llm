"""
Model Analysis Listing.
"""

# pylint: disable=duplicate-code, unused-argument

MAX_CONTEXT_LENGTH_DEFAULT = 512

try:
    import torch
except ImportError:
    print('Library "torch" not installed. Failed to import.')

try:
    from torchinfo import summary
except ImportError:
    print('Library "torchinfo" not installed. Failed to import.')

try:
    from transformers import AutoModelForSeq2SeqLM, BertForSequenceClassification, PretrainedConfig
except ImportError:
    print('Library "transformers" not installed. Failed to import.')


def get_max_context_length(model_name: str) -> int:
    """
    Extract the maximum context length from the raw model configuration.
    """
    raw_config, _ = PretrainedConfig.get_config_dict(model_name)
    return int(raw_config.get("max_length", MAX_CONTEXT_LENGTH_DEFAULT))


def run_classification_scenario() -> None:
    """
    Demonstrate model analysis for an encoder-only classification model.
    """

    model_name = "s-nlp/russian_toxicity_classifier"

    # 1. Import model
    model = BertForSequenceClassification.from_pretrained(model_name, dtype=torch.float32)
    model.eval()

    # 2. Get model config (reflects config.json on HuggingFace website)
    config = model.config
    print(config)

    # 3. Extract model's max context size
    # Pay attention to where it is defined for your model.
    # For some models it is called d_model, for some (generative ones) in decoder section
    embeddings_length = config.max_position_embeddings
    print(embeddings_length)

    # 4. Obtain model's vocab size
    vocab_size = config.vocab_size
    print(vocab_size)

    # 5. Imitating input data - fill full input of the model
    ids = torch.ones(1, embeddings_length, dtype=torch.long)

    # 6. Prepare data based on args of forward method of the corresponding model class
    tokens = {"input_ids": ids, "attention_mask": ids}

    # 7. Call summary method from torchinfo library
    result = summary(model, input_data=tokens, device="cpu", verbose=0)
    print(result)

    # 8. Collect the 7 model properties
    analysis = {
        "input_shape": {key: list(value) for key, value in result.input_size.items()},
        "embedding_size": embeddings_length,
        "output_shape": result.summary_list[-1].output_size,
        "num_trainable_params": result.trainable_params,
        "vocab_size": vocab_size,
        "size": result.total_param_bytes,
        "max_context_length": get_max_context_length(model_name),
    }
    print(analysis)


def run_generation_scenario() -> None:
    """
    Demonstrate model analysis for an encoder-decoder generation model.
    """

    # 9. Load encoder-decoder model
    model_name = "t5-small"
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=torch.float32)
    model.eval()

    # 10. Get model config (reflects config.json on HuggingFace website)
    config = model.config
    print(config)

    # 11. Extract model's max context size
    # Pay attention to where it is defined for your model.
    # For some models it is called d_model, for some (generative ones) in decoder section
    embeddings_length = config.d_model
    print(embeddings_length)

    # 12. Obtain model's vocab size
    vocab_size = config.vocab_size
    print(vocab_size)

    # 13. Imitating input data - fill full input of the model
    ids = torch.ones(1, embeddings_length, dtype=torch.long)

    # 14. Call summary method from torchinfo library
    # Seq2Seq models require decoder_input_ids alongside input_data
    result = summary(
        model,
        input_data=ids,
        decoder_input_ids=ids,
        device="cpu",
        verbose=0,
    )
    print(result)

    # 15. Collect the 7 model properties
    analysis = {
        "input_shape": list(result.input_size),
        "embedding_size": embeddings_length,
        "output_shape": result.summary_list[-1].output_size,
        "num_trainable_params": result.trainable_params,
        "vocab_size": vocab_size,
        "size": result.total_param_bytes,
        "max_context_length": get_max_context_length(model_name),
    }
    print(analysis)


def main() -> None:
    """
    Entrypoint for the listing.
    """

    # Classification scenario
    run_classification_scenario()

    # Generation scenario
    run_generation_scenario()


# TASKS


# Task 1:
def count_embedding_parameters(vocab_size: int, hidden_size: int) -> int:
    """
    Calculate the number of parameters in the token embedding table.

    Args:
        vocab_size (int): Number of tokens in the vocabulary.
        hidden_size (int): Dimensionality of each token embedding vector.

    Returns:
        int: Total number of weights in the embedding table.
    """
    # student implementation goes here
    raise NotImplementedError


# Function calls with expected result:
# count_embedding_parameters(30522, 768) -> 23440896
# count_embedding_parameters(32128, 512) -> 16449536


# Task 2:
def estimate_fp32_size_bytes(num_params: int) -> int:
    """
    Estimate model size in bytes assuming float32 weights (4 bytes per parameter).

    Args:
        num_params (int): Number of model parameters.

    Returns:
        int: Estimated size in bytes.
    """
    # student implementation goes here
    raise NotImplementedError


# Function calls with expected result:
# estimate_fp32_size_bytes(1000) -> 4000
# estimate_fp32_size_bytes(250000) -> 1000000


# Task 3:
def build_dummy_input_ids(embeddings_length: int) -> torch.Tensor:
    """
    Create a dummy input_ids tensor of ones with shape [1, embeddings_length] and dtype torch.long.

    Args:
        embeddings_length (int): Sequence length for the dummy input.

    Returns:
        torch.Tensor: Dummy input_ids tensor.
    """
    # student implementation goes here
    raise NotImplementedError


# Function calls with expected result:
# build_dummy_input_ids(4).shape -> torch.Size([1, 4])
# build_dummy_input_ids(3).tolist() -> [[1, 1, 1]]


# Task 4:
def format_input_shape(
    raw_input_size: tuple[int, ...] | dict[str, tuple[int, ...]],
) -> list[int] | dict[str, list[int]]:
    """
    Convert torchinfo input_size tuples into lists.

    Args:
        raw_input_size (tuple[int, ...] | dict[str, tuple[int, ...]]):
            Input shape returned by torchinfo.summary(...).input_size.

    Returns:
        list[int] | dict[str, list[int]]: Normalized input shape using lists.
    """
    # student implementation goes here
    raise NotImplementedError


# Function calls with expected result:
# format_input_shape((1, 512)) -> [1, 512]
# format_input_shape({"ids": (1, 4), "mask": (1, 4)}) -> {"ids": [1, 4], "mask": [1, 4]}


if __name__ == "__main__":
    main()
