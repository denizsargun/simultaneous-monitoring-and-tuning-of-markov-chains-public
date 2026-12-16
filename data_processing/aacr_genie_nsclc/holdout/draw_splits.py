# Copyright (c) 2025-2026 Deniz Sargun
# SPDX-License-Identifier: AGPL-3.0-only

"""
Draw the patient-level split assignment of the holdout validation, once.

Reads the holdout YAML, deals the assignment from the cohort's current patient
attributes (holdout.splits) and stores it in <validation_directory>/splits/.
Raises if an assignment is stored there already, or if the YAML already names
one in assignment_sha256: an assignment is never redrawn. Prints the SHA-256 of
the stored assignment, which then goes into the YAML as assignment_sha256;
run_holdout refuses any other file.

Keep a backup of the splits directory outside the repository: once a fix
relabels patients, the same draw can't be recreated.

Usage (from the repository root, after the pipeline):
    python3 -m data_processing.aacr_genie_nsclc.holdout.draw_splits \\
        data_processing/aacr_genie_nsclc/holdout/holdout.yaml
"""

import logging
import sys

from data_processing.aacr_genie_nsclc.holdout.run_holdout import (
    LOGGING_FORMAT,
    SPLITS_SUBDIRECTORY_NAME,
    holdout_directories,
)
from data_processing.aacr_genie_nsclc.holdout.splits import (
    draw_and_store_assignment,
    patient_attributes,
)
from simulation.runner import _load_yaml, _require

DRAW_CONFIG_KEYS = {"pipeline_config", "validation_directory", "splits"}


def draw_splits(yaml_path: str) -> str:
    """Draw and store the assignment; return its SHA-256."""
    config = _load_yaml(yaml_path)
    if "assignment_sha256" in config:
        raise ValueError(
            f"{yaml_path} already names a drawn assignment in assignment_sha256: "
            "an assignment is never redrawn"
        )
    unknown_keys = set(config) - DRAW_CONFIG_KEYS
    if unknown_keys:
        raise KeyError(f"Unknown holdout keys: {sorted(unknown_keys)}")
    split_parameters = _require(config, "splits")
    raw_data_directory, work_directory, validation_directory = holdout_directories(
        config
    )
    return draw_and_store_assignment(
        patient_attributes(raw_data_directory, work_directory),
        split_parameters,
        validation_directory / SPLITS_SUBDIRECTORY_NAME,
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    logging.basicConfig(level=logging.INFO, format=LOGGING_FORMAT)
    print(draw_splits(sys.argv[1]))
