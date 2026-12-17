"""
Starter for demonstration of laboratory work.
"""

# pylint: disable=too-many-locals, undefined-variable, unused-import
from pathlib import Path

from admin_utils.constants import (
    DEVICE,
    GLOBAL_BATCH_SIZE_TEST,
    GLOBAL_MAX_LENGTH,
    GLOBAL_NUM_SAMPLES,
)
from core_utils.llm.time_decorator import report_time
from core_utils.project.lab_settings import LabSettings
from lab_7_llm.main import (
    LLMPipeline,
    RawDataImporter,
    RawDataPreprocessor,
    TaskDataset,
)


@report_time
def main() -> None:
    """
    Run the translation pipeline.
    """
    result = None
    sets = LabSettings(Path(__file__).parent / "settings.json")
    imp = RawDataImporter(hf_name=sets.parameters.dataset)
    imp.obtain()
    if imp.raw_data is None:
        raise ValueError('"imp.raw_data" is None')
    proc = RawDataPreprocessor(imp.raw_data)
    proc.transform()
    print(proc.data)
    res = proc.analyze()
    for atr, val in res.items():
        print(f'{atr}: {val}')
    ds = TaskDataset(proc.data.iloc[:GLOBAL_NUM_SAMPLES])
    pl = LLMPipeline(
        model_name=sets.parameters.model,
        dataset=ds,
        max_length=GLOBAL_MAX_LENGTH,
        batch_size=GLOBAL_BATCH_SIZE_TEST,
        device=DEVICE,
    )
    smp = ds[0]
    smpinf = pl.infer_sample(smp)
    print(f'{smp}: {smpinf}')
    dsinf = pl.infer_dataset()
    print(dsinf)
    predp = Path(__file__).parent / 'dist' / 'predictions.csv'
    predp.parent.mkdir(parents=True, exist_ok=True)
    dsinf.to_csv(predp, index=False, encoding="utf-8")
    result = dsinf
    assert result is not None, "Demo does not work correctly"


if __name__ == "__main__":
    main()
