"""
Helpers for the large language models laboratory work.
"""

try:
    from transformers import PretrainedConfig
except ImportError:
    print('Library "transformers" not installed. Failed to import.')


def get_max_context_length(model_name: str) -> int:
    """
    Extract the maximum context length from the raw model configuration.

    Args:
        model_name (str): The name of the pre-trained model.

    Returns:
        int: Maximum context length stored in the configuration, or the default value.
    """
    raw_config, _ = PretrainedConfig.get_config_dict(model_name)
    return int(raw_config.get("max_length", 20))
