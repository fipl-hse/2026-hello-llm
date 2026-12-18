"""
Core utilities.
"""

from pathlib import Path

try:
    import datasets
    import evaluate
except ImportError:
    print("Failed to import evaluate or datasets.")
else:
    _original_factory = evaluate.loading.evaluation_module_factory

    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def _evaluation_module_factory(
        path: str,
        module_type: str | None = None,
        revision: str | datasets.Version | None = None,
        download_config: datasets.DownloadConfig | None = None,
        download_mode: datasets.DownloadMode | None = None,
        force_local_path: str | None = None,
        dynamic_modules_path: str | None = None,
        **download_kwargs: object,
    ) -> evaluate.loading.ImportableModule:
        """
        Create an evaluation module, using the bundled BLEU metric when requested.

        Args:
            path (str): Metric name or path.
            module_type (str | None, optional): Evaluation module type.
            revision (str | datasets.Version | None, optional): Metric revision.
            download_config (datasets.DownloadConfig | None, optional): Download configuration.
            download_mode (datasets.DownloadMode | None, optional): Download mode.
            force_local_path (str | None, optional): Forced local path.
            dynamic_modules_path (str | None, optional): Path for dynamic modules.
            download_kwargs (object): Additional download arguments.

        Returns:
            evaluate.loading.ImportableModule: Importable evaluation module.
        """
        metric_path = str(Path(__file__).parent / "bleu") if path == "bleu" else path
        return _original_factory(
            metric_path,
            module_type=module_type,
            revision=revision,
            download_config=download_config,
            download_mode=download_mode,
            force_local_path=force_local_path,
            dynamic_modules_path=dynamic_modules_path,
            **download_kwargs,
        )

    setattr(evaluate.loading, "evaluation_module_factory", _evaluation_module_factory)
