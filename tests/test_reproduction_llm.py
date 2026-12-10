"""Offline tests for the LLM-rerun helpers in tools/reproduction/."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools/reproduction" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_compare_runs_on_the_items_the_rerun_asked():
    cmp = _load("compare_llm")
    gold = pd.Series({0: "A", 1: "B", 2: "C", 3: None})
    saved = pd.Series({0: "A", 1: "ABSTAIN", 2: "X", 3: "Q"})
    rerun = pd.Series({0: "A", 1: "B", 3: "Q"})  # a sample: item 2 not asked, 3 unscorable
    out = cmp.compare_runs(saved, rerun, gold)
    assert out["n_items"] == 2
    assert out["right_first_saved"] == pytest.approx(0.5)
    assert out["right_first_rerun"] == pytest.approx(1.0)
    assert out["abstained_saved"] == pytest.approx(0.5) and out["abstained_rerun"] == 0
    assert out["same_answer"] == pytest.approx(0.5)


def test_check_ollama_fails_fast_without_a_server():
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/reproduction/check_ollama.py"),
         "http://127.0.0.1:9", "gemma4:31b"], capture_output=True, text=True)
    assert result.returncode == 2
    assert "no Ollama server" in result.stderr
