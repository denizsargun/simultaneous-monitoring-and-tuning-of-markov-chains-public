# Copyright (c) 2025-2026 Deniz Sargun
# SPDX-License-Identifier: AGPL-3.0-only

"""
Raw AACR GENIE BPC NSCLC CSVs to matrix files for the simulation runner.

Steps, with every path and fitting parameter taken from the YAML (Tenet 3):

1. load_raw_tables: the raw CSVs to cleaned parquet tables in the work
   directory.
2. pdl1_categories: the pathology table to a PD-L1 category per patient.
3. For each matrix set: count_transitions (treated and untreated count
   tables), then fit_additive_tuning_matrices (weekly P_0 and the additive T
   per action), written to
   <matrices_directory>/T_additive_complete_nsclc_<matrix set>.pkl. The matrix
   sets are each stratification with all its patients, and each stratification
   a cohort exclusion names (cohort_exclusions) without that exclusion's
   patients, as <stratification>_wo_<exclusion name>.

Per Tenet 6, the raw CSVs, the work tables and the cohort exclusions' record
ID files are patient-level and must never enter version control: a path inside
this repository that git does not ignore raises before anything is read.

Usage (from the repository root):
    python3 -m data_processing.aacr_genie_nsclc.run_pipeline \\
        data_processing/aacr_genie_nsclc/pipeline.yaml
"""

import logging
import subprocess
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List

from data_processing.aacr_genie_nsclc.cohort_exclusions import (
    CohortExclusion,
    name_of_matrix_set,
    read_cohort_exclusion,
)
from data_processing.aacr_genie_nsclc.count_transitions import (
    STRATIFICATIONS,
    TransitionCounter,
)
from data_processing.aacr_genie_nsclc.fit_additive_tuning_matrices import (
    FittingParameters,
    fit_matrices,
    save_matrices,
)
from data_processing.aacr_genie_nsclc.load_raw_tables import load_raw_tables
from data_processing.aacr_genie_nsclc.pdl1_categories import write_pdl1_categories
from simulation.runner import _load_yaml, _require

MATRICES_FILE_NAME_TEMPLATE = "T_additive_complete_nsclc_{matrix_set_name}.pkl"
# Fitting parameters that may be zero; every other one must be positive
FITTING_PARAMETERS_ALLOWED_TO_BE_ZERO = {
    "initial_guess_seed",
    "row_sum_correction_threshold",
}


def _fitting_parameters(fitting_config: Any) -> FittingParameters:
    """The YAML's fitting section; raise on a missing, unknown or invalid key."""
    if not isinstance(fitting_config, dict):
        raise ValueError(f"fitting must be a mapping, got {fitting_config!r}")
    parameter_fields = fields(FittingParameters)
    unknown_keys = set(fitting_config) - {field.name for field in parameter_fields}
    if unknown_keys:
        raise KeyError(f"Unknown fitting keys: {sorted(unknown_keys)}")
    values = {}
    for field in parameter_fields:
        value = _require(fitting_config, field.name, "fitting")
        if isinstance(value, bool) or not isinstance(value, field.type):
            decimal_point_hint = (
                "; YAML reads a number as a float only with a decimal point, as in "
                "1.0e-12"
                if field.type is float
                else ""
            )
            raise TypeError(
                f"fitting.{field.name} must be of type {field.type.__name__}, got "
                f"{value!r}{decimal_point_hint}"
            )
        is_zero_allowed = field.name in FITTING_PARAMETERS_ALLOWED_TO_BE_ZERO
        if value < 0 or (value == 0 and not is_zero_allowed):
            raise ValueError(
                f"fitting.{field.name} must be "
                f"{'non-negative' if is_zero_allowed else 'positive'}, got {value!r}"
            )
        values[field.name] = value
    return FittingParameters(**values)


def _cohort_exclusions(cohort_exclusions_config: Any) -> List[CohortExclusion]:
    """The YAML's cohort_exclusions (name: record_ids and stratifications).

    Raises if a record ID file inside this repository is not git-ignored.
    """
    if not isinstance(cohort_exclusions_config, dict):
        raise ValueError(
            "cohort_exclusions must be a mapping of names to sections ({} for "
            f"none), got {cohort_exclusions_config!r}"
        )
    cohort_exclusions = []
    for name, exclusion_config in cohort_exclusions_config.items():
        config_key = f"cohort_exclusions.{name}"
        if not isinstance(name, str) or not isinstance(exclusion_config, dict):
            raise TypeError(
                f"{config_key} must be a mapping with record_ids and "
                f"stratifications, got {exclusion_config!r}"
            )
        unknown_keys = set(exclusion_config) - {"record_ids", "stratifications"}
        if unknown_keys:
            raise KeyError(f"Unknown {config_key} keys: {sorted(unknown_keys)}")
        record_ids_path_text = _require(exclusion_config, "record_ids", config_key)
        exclusion_stratifications = _require(
            exclusion_config, "stratifications", config_key
        )
        if not isinstance(record_ids_path_text, str):
            raise TypeError(
                f"{config_key}.record_ids must be a file path, got "
                f"{record_ids_path_text!r}"
            )
        _require_stratifications(exclusion_stratifications, f"{config_key}.")
        record_ids_path = Path(record_ids_path_text)
        _require_outside_version_control(record_ids_path, f"{config_key}.record_ids")
        if not record_ids_path.is_file():
            raise FileNotFoundError(
                f"{config_key}.record_ids: file not found: {record_ids_path}"
            )
        cohort_exclusions.append(
            read_cohort_exclusion(
                name, record_ids_path, tuple(exclusion_stratifications)
            )
        )
    return cohort_exclusions


def _require_stratifications(stratifications: Any, config_key_prefix: str) -> None:
    """Raise unless stratifications is a non-empty list of known names."""
    if not isinstance(stratifications, list) or not stratifications:
        raise ValueError(
            f"{config_key_prefix}stratifications must be a non-empty list, got "
            f"{stratifications!r}"
        )
    unknown_stratifications = [
        name for name in stratifications if name not in STRATIFICATIONS
    ]
    if unknown_stratifications:
        raise ValueError(
            f"Unknown {config_key_prefix}stratifications "
            f"{unknown_stratifications!r}; expected names from "
            f"{list(STRATIFICATIONS)}"
        )


def _require_outside_version_control(path: Path, config_key: str) -> None:
    """Raise unless path is outside this repository or ignored by git (Tenet 6)."""
    repository_root = Path(
        subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    resolved_path = path.resolve()
    if (
        resolved_path != repository_root
        and repository_root not in resolved_path.parents
    ):
        return
    ignore_check = subprocess.run(
        ["git", "-C", str(repository_root), "check-ignore", "-q", str(resolved_path)]
    )
    if ignore_check.returncode != 0:
        raise ValueError(
            f"{config_key}={str(path)!r} is inside the repository but not ignored "
            "by git. Per Tenet 6, raw AACR data and every patient-level table "
            "derived from it stay out of version control; use a path that git "
            "ignores."
        )


def run_pipeline(yaml_path: str) -> Dict[str, Path]:
    """Run every step; return the matrix file written for each matrix set."""
    config = _load_yaml(yaml_path)
    raw_data_directory = Path(_require(config, "raw_data_directory"))
    work_directory = Path(_require(config, "work_directory"))
    matrices_directory = Path(_require(config, "matrices_directory"))
    stratifications = _require(config, "stratifications")
    simulation_interval_days = _require(config, "simulation_interval_days")
    fitting_parameters = _fitting_parameters(_require(config, "fitting"))
    cohort_exclusions = _cohort_exclusions(_require(config, "cohort_exclusions"))

    _require_stratifications(stratifications, "")
    if (
        isinstance(simulation_interval_days, bool)
        or not isinstance(simulation_interval_days, int)
        or simulation_interval_days < 1
    ):
        raise ValueError(
            "simulation_interval_days must be a positive integer, got "
            f"{simulation_interval_days!r}"
        )

    for path, config_key in (
        (raw_data_directory, "raw_data_directory"),
        (work_directory, "work_directory"),
        (matrices_directory, "matrices_directory"),
    ):
        _require_outside_version_control(path, config_key)
    if not raw_data_directory.is_dir():
        raise FileNotFoundError(f"raw_data_directory not found: {raw_data_directory}")

    load_raw_tables(raw_data_directory, work_directory)
    write_pdl1_categories(work_directory)

    matrices_directory.mkdir(parents=True, exist_ok=True)
    matrices_paths = {}
    for stratification in stratifications:
        exclusions_of_stratification = [
            cohort_exclusion
            for cohort_exclusion in cohort_exclusions
            if stratification in cohort_exclusion.stratifications
        ]
        for cohort_exclusion in [None, *exclusions_of_stratification]:
            matrix_set_name = name_of_matrix_set(stratification, cohort_exclusion)
            TransitionCounter(
                raw_data_directory, work_directory, stratification, cohort_exclusion
            ).write_count_tables()
            entries = fit_matrices(
                work_directory,
                stratification,
                matrix_set_name,
                simulation_interval_days,
                fitting_parameters,
            )
            matrices_path = matrices_directory / MATRICES_FILE_NAME_TEMPLATE.format(
                matrix_set_name=matrix_set_name
            )
            save_matrices(entries, matrices_path)
            matrices_paths[matrix_set_name] = matrices_path
    return matrices_paths


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(name)s  %(levelname)s  %(message)s",
    )
    run_pipeline(sys.argv[1])
