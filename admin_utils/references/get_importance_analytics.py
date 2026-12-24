"""
Collect and store token importance analytics.

The reference task flows are reused without modification: their datasets
are temporarily wrapped to read ablated texts. For NER the removed words
leave both the source sequence and the per-word target tags, otherwise
predictions and references misalign. Ablated inputs can yield empty
predictions, so CSV readers are wrapped to keep empty strings instead of
NaN. Models already present in the output file are skipped, so an
interrupted collection can be resumed.
"""

# pylint: disable=import-error, wrong-import-order, too-many-locals, assignment-from-no-return, duplicate-code

from decimal import Decimal, ROUND_FLOOR
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from pandas import DataFrame
from tqdm import tqdm

try:
    from transformers import AutoTokenizer, set_seed
except ImportError:
    print('Library "transformers" not installed. Failed to import.')

from admin_utils.constants import (
    ATTENTION_PROBE_TEXT,
    DEVICE,
    GLOBAL_BATCH_SIZE_TEST,
    GLOBAL_MAX_LENGTH,
    GLOBAL_NUM_SAMPLES,
    GLOBAL_SEED,
    QUANTIZATION_EXP,
    TOKEN_IMPORTANCE_TOP_K,
)
from admin_utils.references.get_references import get_task, MainParams
from admin_utils.references.models import EvaluationReferencesModel, ImportanceReferencesModel
from core_utils.llm.metrics import Metrics
from core_utils.llm.raw_data_preprocessor import ColumnNames
from core_utils.project.lab_settings import InferenceParams

from lab_7_llm import main as lab_7_main  # isort:skip
from lab_7_llm.main import TaskDataset as BaseTaskDataset  # isort:skip
from lab_8_analysis.main import LLMPipeline, TaskDataset, remove_tokens_from_text  # isort:skip
from reference_lab_generation.main import GenerationTaskDataset  # isort:skip
from reference_lab_ner import main as ner_main  # isort:skip
from reference_lab_ner.main import NERDataset  # isort:skip
from reference_lab_nli.main import NliTaskDataset  # isort:skip
from reference_lab_open_qa.main import OpenQATaskDataset  # isort:skip

DATASET_CLASSES = (
    BaseTaskDataset,
    GenerationTaskDataset,
    NliTaskDataset,
    OpenQATaskDataset,
)


def make_ablated_getitem(original: Callable, context: dict) -> Callable:
    """
    Wrap a dataset ``__getitem__`` so every source text loses the removed tokens.

    The reference task flows are reused without modification: their datasets
    read ablated texts while targets stay intact.

    Args:
        original (Callable): Original ``__getitem__`` method.
        context (dict): Mutable ablation settings with ``tokenizer`` and ``removed_ids``.

    Returns:
        Callable: Wrapped ``__getitem__`` method.
    """

    def ablated_getitem(self: Any, index: int) -> tuple[str, ...]:
        """
        Retrieve an ablated item from the dataset by index.

        Args:
            index (int): Index of sample in dataset.

        Returns:
            tuple[str, ...]: Source texts without the removed tokens.
        """
        item = original(self, index)
        return tuple(
            remove_tokens_from_text(
                text, context["tokenizer"], context["removed_ids"], GLOBAL_MAX_LENGTH
            )
            for text in item
        )

    return ablated_getitem


def _ablate_word_sequence(words: Any, context: dict) -> tuple[list[str], list[int]]:
    """
    Ablate every word of a token sequence and drop fully removed words.

    Args:
        words (Any): Source words of one sample.
        context (dict): Mutable ablation settings with ``tokenizer`` and ``removed_ids``.

    Returns:
        tuple[list[str], list[int]]: Kept ablated words and their original positions.
    """
    kept_words = []
    kept_indices = []
    for index, word in enumerate(words):
        ablated = remove_tokens_from_text(
            word, context["tokenizer"], context["removed_ids"], GLOBAL_MAX_LENGTH
        )
        if ablated:
            kept_words.append(ablated)
            kept_indices.append(index)
    return kept_words, kept_indices


def make_ablated_ner_getitem(original: Callable, context: dict) -> Callable:
    """
    Wrap the NER dataset ``__getitem__`` so removed words leave the sequence.

    Args:
        original (Callable): Original ``__getitem__`` method.
        context (dict): Mutable ablation settings with ``tokenizer`` and ``removed_ids``.

    Returns:
        Callable: Wrapped ``__getitem__`` method.
    """

    def ablated_getitem(self: Any, index: int) -> tuple[str, ...]:
        """
        Retrieve an ablated word sequence from the dataset by index.

        Args:
            index (int): Index of sample in dataset.

        Returns:
            tuple[str, ...]: Source words without the removed words.
        """
        kept_words, _ = _ablate_word_sequence(original(self, index), context)
        return tuple(kept_words)

    return ablated_getitem


def make_ablated_ner_data(original_fget: Callable, context: dict) -> property:
    """
    Wrap the NER dataset ``data`` property so targets lose the removed words' tags.

    NER references are per-word tags, so a removed word must take its tag
    along, otherwise predictions and references misalign.

    Args:
        original_fget (Callable): Original getter of the ``data`` property.
        context (dict): Mutable ablation settings with ``tokenizer`` and ``removed_ids``.

    Returns:
        property: Wrapped ``data`` property.
    """

    def ablated_data(self: Any) -> DataFrame:
        """
        Access the preprocessed DataFrame with ablated sources and aligned targets.

        Returns:
            pandas.DataFrame: Preprocessed DataFrame without the removed words.
        """
        frame: DataFrame = original_fget(self).copy()
        sources = []
        targets = []
        for words, tags in zip(frame[ColumnNames.SOURCE.value], frame[ColumnNames.TARGET.value]):
            kept_words, kept_indices = _ablate_word_sequence(words, context)
            sources.append(kept_words)
            targets.append([tags[position] for position in kept_indices])
        frame[ColumnNames.SOURCE.value] = sources
        frame[ColumnNames.TARGET.value] = targets
        return frame

    return property(ablated_data)


def make_keep_empty_read_csv(original: Callable) -> Callable:
    """
    Wrap a CSV reader so empty predictions stay empty strings instead of NaN.

    Args:
        original (Callable): Original ``read_csv`` function.

    Returns:
        Callable: Wrapped ``read_csv`` function.
    """

    def read_csv_keep_empty(*args: Any, **kwargs: Any) -> DataFrame:
        """
        Read a CSV without converting empty strings to NaN.

        Args:
            args (Any): Positional arguments of ``read_csv``.
            kwargs (Any): Named arguments of ``read_csv``.

        Returns:
            pandas.DataFrame: Loaded DataFrame.
        """
        kwargs.setdefault("keep_default_na", False)
        result: DataFrame = original(*args, **kwargs)
        return result

    return read_csv_keep_empty


def get_importance(
    model: str, datasets: dict, inference_params: InferenceParams, context: dict
) -> dict:
    """
    Get token importance reference for one model.

    Args:
        model (str): Name of model.
        datasets (dict): Datasets of the model with their metrics.
        inference_params (InferenceParams): Parameters from inference.
        context (dict): Mutable ablation settings shared with patched datasets.

    Returns:
        dict: Reference entry with probe_text, top_tokens and ablated_scores.
    """
    pipeline = LLMPipeline(
        model,
        TaskDataset(DataFrame([])),
        GLOBAL_MAX_LENGTH,
        GLOBAL_BATCH_SIZE_TEST,
        DEVICE,
    )
    top_tokens = pipeline.analyze_token_importance(
        text=ATTENTION_PROBE_TEXT, top_k=TOKEN_IMPORTANCE_TOP_K
    )

    context["tokenizer"] = AutoTokenizer.from_pretrained(model)
    context["removed_ids"] = {token["token"] for token in top_tokens}

    ablated_scores: dict[str, dict[str, Decimal]] = {}
    for dataset_name, metrics in sorted(datasets.items()):
        print(model, dataset_name, flush=True)
        main_params = MainParams(model, dataset_name, [Metrics(metric) for metric in metrics])
        result = get_task(model, main_params, inference_params)
        ablated_scores[dataset_name] = {
            metric: Decimal(result[metric]).quantize(QUANTIZATION_EXP, ROUND_FLOOR)
            for metric in metrics
        }

    return {
        "probe_text": ATTENTION_PROBE_TEXT,
        "top_tokens": top_tokens,
        "ablated_scores": ablated_scores,
    }


def main() -> None:
    """
    Run the token importance reference collection.
    """
    set_seed(GLOBAL_SEED)

    project_root = Path(__file__).parent.parent.parent
    references_dir = Path(__file__).parent / "gold"
    references_path = references_dir / "reference_scores.json"
    destination_path = references_dir / "reference_importance_analytics.json"

    dist_dir = project_root / "dist"
    dist_dir.mkdir(exist_ok=True)

    inference_params = InferenceParams(
        GLOBAL_NUM_SAMPLES,
        GLOBAL_MAX_LENGTH,
        GLOBAL_BATCH_SIZE_TEST,
        dist_dir / "result.csv",
        DEVICE,
    )

    references = EvaluationReferencesModel.from_json(references_path).references
    output_model = ImportanceReferencesModel()
    if destination_path.is_file():
        output_model = ImportanceReferencesModel.model_validate_json(
            destination_path.read_text(encoding="utf-8")
        )

    context: dict[str, Any] = {"tokenizer": None, "removed_ids": set()}
    originals = {dataset_class: dataset_class.__getitem__ for dataset_class in DATASET_CLASSES}
    for dataset_class in DATASET_CLASSES:
        dataset_class.__getitem__ = make_ablated_getitem(  # type: ignore[method-assign]
            originals[dataset_class], context
        )

    ner_getitem = NERDataset.__getitem__
    ner_data = NERDataset.__dict__.get("data")
    NERDataset.__getitem__ = make_ablated_ner_getitem(  # type: ignore[method-assign]
        ner_getitem, context
    )
    NERDataset.data = make_ablated_ner_data(  # type: ignore[assignment]
        BaseTaskDataset.data.fget, context
    )

    original_read_csv = pd.read_csv
    keep_empty_read_csv = make_keep_empty_read_csv(original_read_csv)
    pd.read_csv = keep_empty_read_csv  # type: ignore[assignment]
    lab_7_read_csv = lab_7_main.read_csv
    ner_read_csv = ner_main.read_csv
    lab_7_main.read_csv = keep_empty_read_csv  # type: ignore[assignment]
    ner_main.read_csv = keep_empty_read_csv  # type: ignore[assignment]

    try:
        for model_name in tqdm(sorted(references)):
            if model_name in output_model.root:
                continue
            print(model_name, flush=True)
            output_model.add(
                model_name,
                get_importance(model_name, references[model_name], inference_params, context),
            )
            output_model.dump(destination_path)
    finally:
        for dataset_class, original in originals.items():
            dataset_class.__getitem__ = original  # type: ignore[method-assign]
        NERDataset.__getitem__ = ner_getitem  # type: ignore[method-assign]
        if ner_data is None:
            del NERDataset.data
        else:
            NERDataset.data = ner_data  # type: ignore[assignment]
        pd.read_csv = original_read_csv  # type: ignore[assignment]
        lab_7_main.read_csv = lab_7_read_csv  # type: ignore[assignment]
        ner_main.read_csv = ner_read_csv  # type: ignore[assignment]


if __name__ == "__main__":
    main()
