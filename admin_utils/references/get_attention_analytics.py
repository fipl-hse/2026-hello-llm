"""
Collect and store attention analytics.
"""

# pylint: disable=import-error, wrong-import-order

from pathlib import Path

from pandas import DataFrame
from tqdm import tqdm

try:
    from transformers import set_seed
except ImportError:
    print('Library "transformers" not installed. Failed to import.')

from admin_utils.constants import (
    ATTENTION_PROBE_TEXT,
    ATTENTION_TOP_K,
    DEVICE,
    GLOBAL_INFERENCE_BATCH_SIZE,
    GLOBAL_MAX_LENGTH,
    GLOBAL_SEED,
)
from admin_utils.references.models import (
    AttentionReferencesModel,
    EvaluationReferencesModel,
)
from lab_8_analysis.main import LLMPipeline, TaskDataset


def get_task(model: str, layer: int, head: int) -> dict:
    """
    Get attention reference for one model.

    Args:
        model (str): Name of model
        layer (int, optional): Attention layer index. Defaults to 0.
        head (int, optional): Attention head index. Defaults to 0.

    Returns:
        dict: Reference entry with probe_text, layer, head
            and the top attention pairs.
    """
    pipeline = LLMPipeline(
        model,
        TaskDataset(DataFrame([])),
        GLOBAL_MAX_LENGTH,
        GLOBAL_INFERENCE_BATCH_SIZE,
        DEVICE,
    )
    return {
        "probe_text": ATTENTION_PROBE_TEXT,
        "layer": layer,
        "head": head,
        "top_pairs": pipeline.analyze_attention(
            text=ATTENTION_PROBE_TEXT, top_k=ATTENTION_TOP_K, layer=layer, head=head
        ),
    }


def main() -> None:
    """
    Run the attention reference collection.
    """
    set_seed(GLOBAL_SEED)

    references_dir = Path(__file__).parent / "gold"
    references_path = references_dir / "reference_scores.json"
    destination_path = references_dir / "reference_attention_analytics.json"

    input_references = EvaluationReferencesModel.from_json(references_path).references
    output_model = AttentionReferencesModel()

    for model_name in tqdm(sorted(input_references)):
        print(model_name, flush=True)
        output_model.add(model_name, get_task(model=model_name, layer=0, head=0))

    output_model.dump(destination_path)


if __name__ == "__main__":
    main()
