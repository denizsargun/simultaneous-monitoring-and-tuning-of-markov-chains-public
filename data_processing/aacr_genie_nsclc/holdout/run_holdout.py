# Copyright (c) 2025-2026 Deniz Sargun
# SPDX-License-Identifier: AGPL-3.0-only

"""
Holdout validation of the NSCLC matrices.

Steps, with every parameter taken from the YAML (Tenet 3):

1. splits: load the patient-level split assignment (holdout.splits) and check
   it against the YAML's assignment_sha256 and splits section. It is drawn
   once, beforehand, with draw_splits.
2. validation_file: refit the matrices on each patient fold's training
   patients and write them, with aggregates of the held-out patients, to the
   validation file the dashboard's accuracy tab loads (holdout.validation_file).

The pipeline must have run first: the cohort is read from its work directory.
Per Tenet 6 the assignment is patient-level, so a validation directory inside
this repository that git does not ignore raises before anything is read.

Usage (from the repository root):
    python3 -m data_processing.aacr_genie_nsclc.holdout.run_holdout \\
        data_processing/aacr_genie_nsclc/holdout/holdout.yaml
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

from data_processing.aacr_genie_nsclc.holdout.splits import (
    load_assignment,
    patient_attributes,
)
from data_processing.aacr_genie_nsclc.holdout.validation_file import (
    build_validation_file,
    validate_validation_file_config,
    write_validation_file,
)
from data_processing.aacr_genie_nsclc.run_pipeline import (
    _fitting_parameters,
    _require_outside_version_control,
)
from simulation.runner import _load_yaml, _require

HOLDOUT_CONFIG_KEYS = {
    "pipeline_config",
    "validation_directory",
    "splits",
    "assignment_sha256",
    "validation_file",
}
SPLITS_SUBDIRECTORY_NAME = "splits"
LOGGING_FORMAT = "%(asctime)s  %(name)s  %(levelname)s  %(message)s"


def holdout_directories(config: Dict[str, Any]) -> Tuple[Path, Path, Path]:
    """(raw data, work, validation) directories of a holdout config.

    Raises (Tenet 6) if the validation directory is inside this repository and
    not ignored by git.
    """
    pipeline_config = _load_yaml(_require(config, "pipeline_config"))
    raw_data_directory = Path(_require(pipeline_config, "raw_data_directory"))
    work_directory = Path(_require(pipeline_config, "work_directory"))
    validation_directory = Path(_require(config, "validation_directory"))
    _require_outside_version_control(validation_directory, "validation_directory")
    return raw_data_directory, work_directory, validation_directory


def run_holdout(yaml_path: str) -> pd.DataFrame:
    """Run every step; return the split assignment."""
    config = _load_yaml(yaml_path)
    unknown_keys = set(config) - HOLDOUT_CONFIG_KEYS
    if unknown_keys:
        raise KeyError(f"Unknown holdout keys: {sorted(unknown_keys)}")
    split_parameters = _require(config, "splits")
    expected_assignment_sha256 = _require(config, "assignment_sha256")
    validation_file_config = _require(config, "validation_file")
    validate_validation_file_config(validation_file_config, split_parameters)
    pipeline_config = _load_yaml(_require(config, "pipeline_config"))
    raw_data_directory, work_directory, validation_directory = holdout_directories(
        config
    )
    assignment = load_assignment(
        patient_attributes(raw_data_directory, work_directory),
        split_parameters,
        validation_directory / SPLITS_SUBDIRECTORY_NAME,
        expected_assignment_sha256,
    )
    write_validation_file(
        build_validation_file(
            raw_data_directory,
            work_directory,
            assignment,
            split_parameters,
            expected_assignment_sha256,
            validation_file_config,
            _require(pipeline_config, "simulation_interval_days"),
            _fitting_parameters(_require(pipeline_config, "fitting")),
        ),
        validation_directory / validation_file_config["file_name"],
    )
    return assignment


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    logging.basicConfig(level=logging.INFO, format=LOGGING_FORMAT)
    run_holdout(sys.argv[1])
