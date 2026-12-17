"""Baseline: SafeCoder (He et al., ICML 2024) -- instruction tuning for secure
code generation.

The trained adapter is produced by `train_safecoder.py`, which reproduces
SafeCoder's loss (`safecoder/trainer.py::Trainer.step`): cross-entropy on the
security-relevant tokens of the secure variant, *unlikelihood* on those of the
insecure variant, ordinary cross-entropy on the utility dataset, and an
optional KL term on the remaining tokens.  At evaluation time the adapter is
merged, so generation runs through exactly the same code path as every other
row of the comparison.
"""
import os

from common.config import CACHE_ROOT
from .base import Method


def adapter_path(model_name, tag="safecoder"):
    return os.path.join(CACHE_ROOT, model_name, f"{tag}_lora")


class SafeCoderFT(Method):
    name = "safecoder"

    def __init__(self, runner, model_name="QC-3B", adapter=None, **kwargs):
        super().__init__(runner, **kwargs)
        from peft import PeftModel
        path = adapter or adapter_path(model_name)
        if not os.path.isdir(path):
            raise FileNotFoundError(
                f"no SafeCoder adapter at {path}; run train_safecoder.py first")
        runner.model = PeftModel.from_pretrained(runner.model, path).merge_and_unload()
        runner.model.eval()
        self.adapter = path

    def describe(self):
        return {"name": self.name, "adapter": self.adapter}
