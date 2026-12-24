"""
Laboratory work.

Working with Large Language Models.
"""

# pylint: disable=too-few-public-methods, undefined-variable, too-many-arguments, super-init-not-called, duplicate-code, too-many-locals, unused-argument, ungrouped-imports, unused-import
from pathlib import Path
from typing import Iterable, Sequence

try:
    from pandas import DataFrame, read_csv, Series
except ImportError:
    print('Library "pandas" not installed. Failed to import.')
    DataFrame = dict  # type: ignore
try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ImportError:
    print('Library "torch" not installed. Failed to import.')
    Dataset = None  # type: ignore
try:
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForSeq2SeqLM,
        AutoModelForSequenceClassification,
        AutoModelForTokenClassification,
        AutoTokenizer,
        DebertaV2ForQuestionAnswering,
        ElectraForCausalLM,
        EncoderDecoderModel,
        MBartForConditionalGeneration,
    )
except ImportError:
    print('Library "transformers" not installed. Failed to import.')
try:
    from datasets import load_dataset
except ImportError:
    print('Library "datasets" not installed. Failed to import.')
try:
    from evaluate import load
except ImportError:
    print('Library "evaluate" not installed. Failed to import.')
try:
    from torchinfo import summary
except ImportError:
    print('Library "torchinfo" not installed. Failed to import.')
from core_utils.llm.llm_pipeline import AbstractLLMPipeline
from core_utils.llm.metrics import Metrics
from core_utils.llm.raw_data_importer import AbstractRawDataImporter
from core_utils.llm.raw_data_preprocessor import AbstractRawDataPreprocessor
from core_utils.llm.task_evaluator import AbstractTaskEvaluator
from core_utils.llm.time_decorator import report_time


def remove_tokens_from_text(
    text: str, tokenizer: AutoTokenizer, token_ids: Iterable[int], max_length: int
) -> str:
    """
    Remove the given token ids from a text and decode the result back to a string.

    The text is tokenized with truncation, every occurrence of the given
    token ids is dropped and the remaining ids are decoded without special
    tokens, so re-tokenization restores them.

    Args:
        text (str): Text to ablate.
        tokenizer (AutoTokenizer): Tokenizer used to encode and decode the text.
        token_ids (Iterable[int]): Token ids to remove.
        max_length (int): Maximum number of tokens kept before removal.

    Returns:
        str: Text without the removed tokens.
    """


class RawDataImporter(AbstractRawDataImporter):
    """
    A class that imports the HuggingFace dataset.
    """

    @report_time
    def obtain(self) -> None:
        """
        Download a dataset.

        Raises:
            TypeError: In case of downloaded dataset is not DataFrame
        """


class RawDataPreprocessor(AbstractRawDataPreprocessor):
    """
    A class that analyzes and preprocesses a dataset.
    """

    def analyze(self) -> dict:
        """
        Analyze a dataset.

        Returns:
            dict: Dataset key properties
        """

    @report_time
    def transform(self) -> None:
        """
        Apply preprocessing transformations to the raw dataset.
        """


class TaskDataset(Dataset):
    """
    A class that converts DataFrame to Dataset and works with it.
    """

    def __init__(self, data: DataFrame) -> None:
        """
        Initialize an instance of TaskDataset.

        Args:
            data (pandas.DataFrame): Original data
        """

    def __len__(self) -> int:
        """
        Return the number of items in the dataset.

        Returns:
            int: The number of items in the dataset
        """

    def __getitem__(self, index: int) -> tuple[str, ...]:
        """
        Retrieve an item from the dataset by index.

        Args:
            index (int): Index of sample in dataset

        Returns:
            tuple[str, ...]: The item to be received
        """

    @property
    def data(self) -> DataFrame:
        """
        Property with access to preprocessed DataFrame.

        Returns:
            pandas.DataFrame: Preprocessed DataFrame
        """


class LLMPipeline(AbstractLLMPipeline):
    """
    A class that initializes a model and infers it.
    """

    def __init__(
        self, model_name: str, dataset: TaskDataset, max_length: int, batch_size: int, device: str
    ) -> None:
        """
        Initialize an instance.

        Args:
            model_name (str): The name of the pre-trained model
            dataset (TaskDataset): The dataset used
            max_length (int): The maximum length of generated sequence
            batch_size (int): The size of the batch inside DataLoader
            device (str): The device for inference
        """

    def analyze_model(self) -> dict:
        """
        Analyze model computing properties.

        Returns:
            dict: Properties of a model
        """

    def analyze_attention(self, text: str, top_k: int, layer: int, head: int) -> list[dict]:
        """
        Analyze one attention head: save its heatmap and return top pairs.

        Args:
            text (str): Text to analyze.
            top_k (int): Number of top attention links to return.
            layer (int): Attention layer index.
            head (int): Attention head index.

        Raises:
            ValueError: If the model is not initialized or the text is empty.
            IndexError: If the layer or head index is out of range.

        Returns:
            list[dict]: One dict per strongest attention link with keys
                query_index, query_token, query_text, key_index, key_token,
                key_text, attention. ``*_token`` is the numeric token id,
                ``*_text`` its decoded text. Exactly the top ``top_k``
                pairs, sorted by attention descending.
        """

    def analyze_token_importance(self, text: str, top_k: int) -> list[dict]:
        """
        Average attention over all layers and heads and rank tokens by importance.

        Importance of a token is the mean attention it receives from all queries
        (the column mean of the averaged attention matrix). Special tokens are
        excluded from the ranking.

        Args:
            text (str): Text to analyze.
            top_k (int): Number of important tokens to report.

        Raises:
            ValueError: If the model is not initialized or the text is empty.

        Returns:
            list[dict]: One dict per important token with keys index, token,
                text, importance. ``token`` is the numeric token id, ``text``
                its decoded text. Exactly the top ``top_k`` tokens, sorted by
                importance descending; ties are broken by the smaller index.
        """

    @report_time
    def infer_dataset_without_tokens(self, token_ids: list[int]) -> DataFrame:
        """
        Infer model on the whole dataset with the given tokens removed from inputs.

        Every source text is ablated with ``remove_tokens_from_text`` before
        inference, the rest of the pipeline is the same as in ``infer_dataset``.
        For NER, tags of removed words are removed from the target column to keep
        it aligned with the remaining source words.

        Args:
            token_ids (list[int]): Token ids to remove from every source text.

        Returns:
            DataFrame: Data with targets and ablated predictions.
        """

    @report_time
    def infer_sample(self, sample: tuple[str, ...]) -> str | None:
        """
        Infer model on a single sample.

        Args:
            sample (tuple[str, ...]): The given sample for inference with model

        Returns:
            str | None: A prediction
        """

    @report_time
    def infer_dataset(self) -> DataFrame:
        """
        Infer model on a whole dataset.

        Returns:
            DataFrame: Data with predictions
        """

    @torch.no_grad()
    def _infer_batch(self, sample_batch: Sequence[tuple[str, ...]]) -> list[str]:
        """
        Infer model on a single batch.

        Args:
            sample_batch (Sequence[tuple[str, ...]]): Batch to infer the model

        Returns:
            list[str]: Model predictions as strings
        """


class TaskEvaluator(AbstractTaskEvaluator):
    """
    A class that compares prediction quality using the specified metric.
    """

    def __init__(self, data_path: Path, metrics: Iterable[Metrics]) -> None:
        """
        Initialize an instance of Evaluator.

        Args:
            data_path (pathlib.Path): Path to predictions
            metrics (Iterable[Metrics]): List of metrics to check
        """

    def run(self) -> dict:
        """
        Evaluate the predictions against the references using the specified metric.

        Returns:
            dict: A dictionary containing information about the calculated metric
        """
