# SPDX-FileCopyrightText: 2026 Bence Göblyös
# SPDX-License-Identifier: MIT
"""Command-line arguments shared by the analysis scripts."""

from __future__ import annotations

import argparse
from pathlib import Path

ANALYSIS_DIR = Path(__file__).resolve().parent.parent
# The scripts live in the analysis folder of the dataset repository.
DATASET_DIR = ANALYSIS_DIR.parent
RESULTS_DIR = ANALYSIS_DIR / "results"


def make_parser(description: str | None) -> argparse.ArgumentParser:
    """Return a parser for the arguments that every script takes.

    Parameters
    ----------
    description
        Help text, normally the docstring of the script.

    Returns
    -------
    argparse.ArgumentParser
        Parser with the optional positional argument ``dataset``, the root
        folder of the dataset, and the option ``--results``, the folder of
        the JSON result files and figures.
    """
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=DATASET_DIR,
        help=f"root folder of the dataset (default: {DATASET_DIR})",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=RESULTS_DIR,
        help=f"folder for the result files and figures (default: {RESULTS_DIR})",
    )
    return parser
