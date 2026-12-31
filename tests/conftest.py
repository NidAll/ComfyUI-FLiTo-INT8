"""Run with the ComfyUI interpreter: COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests"""
import importlib
import os
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [os.environ.get("COMFYUI_PATH", str(ROOT.parents[1])), str(ROOT), str(ROOT / "scripts")]
sys.argv = sys.argv[:1]
from comfy.cli_args import args  # noqa: E402

args.cpu = args.cpu or not torch.cuda.is_available()


@pytest.fixture(autouse=True)
def inference():
    with torch.inference_mode():
        torch.manual_seed(0)
        yield


@pytest.fixture
def geometry():
    return importlib.import_module("flito.geometry")
