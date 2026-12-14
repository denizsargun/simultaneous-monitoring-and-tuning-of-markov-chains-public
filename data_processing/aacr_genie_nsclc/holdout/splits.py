# Copyright (c) 2025-2026 Deniz Sargun
# SPDX-License-Identifier: AGPL-3.0-only

"""
Patient-level splits for holdout validation.

Every patient of the SPLIT_STRATIFICATION cohort (every single-cancer Stage IV
patient; the other stratifications keep a subset of them) is assigned once:

1. Lockbox: the patients are dealt into equal parts within strata, and part
   LOCKBOX_PART is the lockbox. Lockbox patients stay out of all development
   work.
2. Patient folds: for each seed, the other (development) patients are dealt
   into folds within the same strata. Each development patient is in exactly
   one test fold per seed.

The patient is the unit, so all of a patient's events, pairs, regimens and
endpoints fall on one side of every split.

The assignment is drawn once (draw_and_store_assignment) and stored with the
patient attributes it was drawn from, each as <attribute>_at_draw. Every later
step loads it (load_assignment), which raises if the stored file's SHA-256, the
split parameters or the cohort's patients differ from the draw's. It is never
re-dealt from current labels, so a fix that relabels patients keeps every fold.

Institution folds were dropped on 2026-12-13 (see RETIRED_SPLIT_PARAMETER_KEYS).
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
import pandas as pd

from data_processing.aacr_genie_nsclc.count_transitions import (
    ACTION_BY_REGIMEN_CATEGORY,
    TransitionCounter,
)
from data_processing.aacr_genie_nsclc.load_raw_tables import require_columns
from data_processing.aacr_genie_nsclc.regimen_categories import nccn_regimen_category

logger = logging.getLogger(__name__)

# Its cohort holds every patient; the other stratifications keep a subset
SPLIT_STRATIFICATION = "targ_pdl1"
FIRST_LINE_REGIMEN_NUMBER = 1
# First-line action group of a patient without a regimen, or whose first
# regimen falls in an excluded regimen category
NO_FIRST_LINE_ACTION_GROUP = "none"
OVERALL_SURVIVAL_STATUSES = {0, 1}
# Patient attributes the strata are drawn from
ATTRIBUTE_COLUMN_NAMES = [
    "category",
    "first_line_action_group",
    "overall_survival_status",
]
LOCKBOX_PART = 0
# Institution folds (each test institution's development patients held out in
# turn) were dropped on 2026-12-13. The parameters stored with the draw still
# list them, and the stored assignment still holds each patient's institution at
# the draw; load_assignment ignores both, and logs it. They were derived on load
# and never changed the lockbox or the patient folds.
RETIRED_SPLIT_PARAMETER_KEYS = ("institution_folds",)
ASSIGNMENT_FILE_NAME = "assignment.parquet"
SPLIT_PARAMETERS_FILE_NAME = "split_parameters.json"


# ======================================================================
# Patients
# ======================================================================


def patient_attributes(raw_data_directory: Path, work_directory: Path) -> pd.DataFrame:
    """One row per cohort patient: record_id and the ATTRIBUTE_COLUMN_NAMES.

    The splits deal every patient, so no cohort exclusion applies.
    """
    cohort = TransitionCounter(
        raw_data_directory, work_directory, SPLIT_STRATIFICATION, None
    ).cohort()
    if cohort["record_id"].duplicated().any():
        raise ValueError("The cohort has duplicate patients")
    unknown_overall_survival_statuses = (
        set(cohort["os_dx_status"]) - OVERALL_SURVIVAL_STATUSES
    )
    if unknown_overall_survival_statuses:
        raise ValueError(
            "Unknown os_dx_status values: "
            f"{sorted(unknown_overall_survival_statuses)}"
        )

    regimens = pd.read_csv(
        raw_data_directory / "regimen_cancer_level_dataset.csv", low_memory=False
    )
    require_columns(
        regimens,
        ["record_id", "regimen_number_within_cancer", "regimen_drugs"],
        "regimen_cancer_level_dataset.csv",
    )
    first_line_regimens = regimens[
        regimens["record_id"].isin(set(cohort["record_id"]))
        & (regimens["regimen_number_within_cancer"] == FIRST_LINE_REGIMEN_NUMBER)
    ]
    if first_line_regimens["record_id"].duplicated().any():
        raise ValueError("A cohort patient has more than one first-line regimen")
    first_line_action_by_record_id = (
        first_line_regimens.set_index("record_id")["regimen_drugs"]
        .apply(nccn_regimen_category)
        .map(ACTION_BY_REGIMEN_CATEGORY)
    )

    attributes = pd.DataFrame(
        {
            "record_id": cohort["record_id"].to_numpy(),
            "category": cohort["category"].to_numpy(),
            "first_line_action_group": cohort["record_id"]
            .map(first_line_action_by_record_id)
            .to_numpy(),
            "overall_survival_status": cohort["os_dx_status"].astype(int).to_numpy(),
        }
    )
    without_first_line_action = attributes["first_line_action_group"].isna()
    attributes.loc[without_first_line_action, "first_line_action_group"] = (
        NO_FIRST_LINE_ACTION_GROUP
    )
    logger.info(
        f"First-line action group {NO_FIRST_LINE_ACTION_GROUP!r}: "
        f"{int(without_first_line_action.sum())} patients without a modelled "
        "first-line regimen"
    )
    return attributes


# ======================================================================
# Dealing
# ======================================================================


def deal_into_parts(
    attributes: pd.DataFrame,
    strata_column_names: List[str],
    number_of_parts: int,
    seed: int,
) -> pd.Series:
    """Part index of each patient (aligned with attributes), dealt within strata.

    The strata are visited in sorted order. Within a stratum the patients,
    sorted by record_id, are shuffled by one random generator seeded once and
    dealt to the parts in turn; the turn carries over from one stratum to the
    next. Part sizes then differ by at most one, and so do the counts of any
    stratum in any two parts. A missing stratum value raises.
    """
    if attributes[strata_column_names].isna().any().any():
        raise ValueError(
            f"Missing values in the strata columns {strata_column_names}; every "
            "patient needs a stratum"
        )
    random_generator = np.random.default_rng(seed)
    part_by_record_id = {}
    next_part = 0
    for _, stratum in attributes.groupby(strata_column_names, sort=True):
        for record_id in random_generator.permutation(
            np.sort(stratum["record_id"].to_numpy())
        ):
            part_by_record_id[record_id] = next_part
            next_part = (next_part + 1) % number_of_parts
    return attributes["record_id"].map(part_by_record_id)


def attribute_at_draw_column_name(attribute_column_name: str) -> str:
    """Assignment column holding an attribute's value at the draw."""
    return f"{attribute_column_name}_at_draw"


def patient_fold_column_name(seed: int) -> str:
    """Assignment column of the patient folds dealt with this seed."""
    return f"patient_fold_seed_{seed}"


def draw_assignment(
    attributes: pd.DataFrame, split_parameters: Dict[str, Any]
) -> pd.DataFrame:
    """A new assignment: record_id, the attributes at the draw, the lockbox flag
    and one fold column per seed (missing for lockbox patients)."""
    strata_column_names = split_parameters["strata"]
    lockbox_parameters = split_parameters["lockbox"]
    patient_folds_parameters = split_parameters["patient_folds"]

    assignment = pd.DataFrame({"record_id": attributes["record_id"].to_numpy()})
    for attribute_column_name in ATTRIBUTE_COLUMN_NAMES:
        assignment[attribute_at_draw_column_name(attribute_column_name)] = attributes[
            attribute_column_name
        ].to_numpy()
    lockbox_parts = deal_into_parts(
        attributes,
        strata_column_names,
        lockbox_parameters["number_of_parts"],
        lockbox_parameters["seed"],
    )
    assignment["lockbox"] = (lockbox_parts == LOCKBOX_PART).to_numpy()
    development_attributes = attributes[~assignment["lockbox"].to_numpy()]
    for seed in patient_folds_parameters["seeds"]:
        folds = deal_into_parts(
            development_attributes,
            strata_column_names,
            patient_folds_parameters["number_of_folds"],
            seed,
        )
        fold_by_record_id = dict(zip(development_attributes["record_id"], folds))
        assignment[patient_fold_column_name(seed)] = (
            assignment["record_id"].map(fold_by_record_id).astype("Int64")
        )
    return assignment


# ======================================================================
# Parameters (Tenet 3: every key required, unknown keys raise)
# ======================================================================


def _require_exact_keys(mapping: Any, expected_keys: Set[str], section: str) -> None:
    if not isinstance(mapping, dict):
        raise ValueError(f"{section} must be a mapping, got {mapping!r}")
    missing_keys = expected_keys - set(mapping)
    if missing_keys:
        raise KeyError(f"{section} lacks required keys {sorted(missing_keys)}")
    unknown_keys = set(mapping) - expected_keys
    if unknown_keys:
        raise KeyError(f"{section} has unknown keys {sorted(unknown_keys)}")


def _require_integer(value: Any, minimum: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


def _require_distinct_list(values: Any, name: str) -> None:
    if not isinstance(values, list) or not values or len(set(values)) != len(values):
        raise ValueError(f"{name} must be a non-empty list without repeats")


def validate_split_parameters(split_parameters: Any) -> None:
    """Raise unless split_parameters is a complete, valid `splits` section."""
    _require_exact_keys(
        split_parameters,
        {"strata", "lockbox", "patient_folds"},
        "splits",
    )
    strata_column_names = split_parameters["strata"]
    _require_distinct_list(strata_column_names, "splits.strata")
    unknown_strata = set(strata_column_names) - set(ATTRIBUTE_COLUMN_NAMES)
    if unknown_strata:
        raise ValueError(
            f"splits.strata {sorted(unknown_strata)} are not patient attributes "
            f"{ATTRIBUTE_COLUMN_NAMES}"
        )

    lockbox_parameters = split_parameters["lockbox"]
    _require_exact_keys(lockbox_parameters, {"number_of_parts", "seed"}, "lockbox")
    _require_integer(
        lockbox_parameters["number_of_parts"], 2, "lockbox.number_of_parts"
    )
    _require_integer(lockbox_parameters["seed"], 0, "lockbox.seed")

    patient_folds_parameters = split_parameters["patient_folds"]
    _require_exact_keys(
        patient_folds_parameters, {"number_of_folds", "seeds"}, "patient_folds"
    )
    _require_integer(
        patient_folds_parameters["number_of_folds"], 2, "patient_folds.number_of_folds"
    )
    _require_distinct_list(patient_folds_parameters["seeds"], "patient_folds.seeds")
    for seed in patient_folds_parameters["seeds"]:
        _require_integer(seed, 0, "patient_folds.seeds entry")


# ======================================================================
# The stored assignment
# ======================================================================


def assignment_sha256(assignment_path: Path) -> str:
    """SHA-256 of the stored assignment file."""
    return hashlib.sha256(assignment_path.read_bytes()).hexdigest()


def _log_part_sizes(assignment: pd.DataFrame, split_parameters: Dict[str, Any]) -> None:
    number_in_lockbox = int(assignment["lockbox"].sum())
    logger.info(
        f"lockbox: {number_in_lockbox} lockbox, "
        f"{len(assignment) - number_in_lockbox} development"
    )
    parts_by_split = {
        patient_fold_column_name(seed): assignment[patient_fold_column_name(seed)]
        for seed in split_parameters["patient_folds"]["seeds"]
    }
    for split_name, parts in parts_by_split.items():
        part_sizes = parts.value_counts().sort_index()
        logger.info(
            f"{split_name}: "
            + ", ".join(f"{part} {size}" for part, size in part_sizes.items())
        )


def draw_and_store_assignment(
    attributes: pd.DataFrame,
    split_parameters: Dict[str, Any],
    splits_directory: Path,
) -> str:
    """Draw the assignment, store it in splits_directory, return its SHA-256.

    Raises if splits_directory already holds an assignment or its parameters:
    an assignment is never redrawn.
    """
    validate_split_parameters(split_parameters)
    assignment_path = splits_directory / ASSIGNMENT_FILE_NAME
    split_parameters_path = splits_directory / SPLIT_PARAMETERS_FILE_NAME
    existing_paths = [
        str(path) for path in (assignment_path, split_parameters_path) if path.exists()
    ]
    if existing_paths:
        raise FileExistsError(
            f"{existing_paths} already exist: an assignment is never redrawn"
        )

    splits_directory.mkdir(parents=True, exist_ok=True)
    assignment = draw_assignment(attributes, split_parameters)
    assignment.to_parquet(assignment_path, index=False)
    split_parameters_path.write_text(json.dumps(split_parameters, indent=1))
    _log_part_sizes(assignment, split_parameters)
    stored_assignment_sha256 = assignment_sha256(assignment_path)
    logger.info(
        f"Drew the assignment into {assignment_path}; SHA-256 "
        f"{stored_assignment_sha256}"
    )
    return stored_assignment_sha256


def load_assignment(
    attributes: pd.DataFrame,
    split_parameters: Dict[str, Any],
    splits_directory: Path,
    expected_assignment_sha256: str,
) -> pd.DataFrame:
    """The stored assignment, checked against the draw.

    Raises if the stored file is missing or its SHA-256 differs from
    expected_assignment_sha256, if split_parameters differ from those of the
    draw (ignoring RETIRED_SPLIT_PARAMETER_KEYS in the stored ones), or if the
    cohort's patients differ from the assignment's. Logs how many patients'
    current attributes differ from those at the draw; the stored folds are kept
    regardless.
    """
    validate_split_parameters(split_parameters)
    assignment_path = splits_directory / ASSIGNMENT_FILE_NAME
    split_parameters_path = splits_directory / SPLIT_PARAMETERS_FILE_NAME
    for path in (assignment_path, split_parameters_path):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. The assignment is drawn once (draw_splits) and "
                "never redrawn; restore it from its backup."
            )
    stored_assignment_sha256 = assignment_sha256(assignment_path)
    if stored_assignment_sha256 != expected_assignment_sha256:
        raise ValueError(
            f"The SHA-256 of {assignment_path} is {stored_assignment_sha256}, not "
            f"assignment_sha256 {expected_assignment_sha256}: it is not the drawn "
            "assignment. Restore that one from its backup; it is never redrawn."
        )
    stored_split_parameters = json.loads(split_parameters_path.read_text())
    retired_split_parameter_keys = [
        key for key in RETIRED_SPLIT_PARAMETER_KEYS if key in stored_split_parameters
    ]
    if retired_split_parameter_keys:
        logger.info(
            f"Ignoring retired split parameters stored with the draw: "
            f"{retired_split_parameter_keys}"
        )
    for key in retired_split_parameter_keys:
        del stored_split_parameters[key]
    if stored_split_parameters != split_parameters:
        raise ValueError(
            f"The split parameters differ from those the assignment was drawn with "
            f"({split_parameters_path}: {stored_split_parameters!r}). An assignment "
            "is never redrawn: restore those parameters."
        )

    assignment = pd.read_parquet(assignment_path)
    current_record_ids = set(attributes["record_id"])
    stored_record_ids = set(assignment["record_id"])
    if current_record_ids != stored_record_ids:
        raise ValueError(
            f"The cohort's patients differ from those of {assignment_path}: "
            f"{len(current_record_ids - stored_record_ids)} new, "
            f"{len(stored_record_ids - current_record_ids)} gone"
        )

    current_attributes = attributes.set_index("record_id").reindex(
        assignment["record_id"]
    )
    number_changed_by_attribute = {
        attribute_column_name: int(
            (
                current_attributes[attribute_column_name].astype(str).to_numpy()
                != assignment[attribute_at_draw_column_name(attribute_column_name)]
                .astype(str)
                .to_numpy()
            ).sum()
        )
        for attribute_column_name in ATTRIBUTE_COLUMN_NAMES
    }
    logger.info(
        "Patients whose attributes changed since the draw (folds kept): "
        f"{number_changed_by_attribute}"
    )
    _log_part_sizes(assignment, split_parameters)
    logger.info(f"Loaded the assignment from {assignment_path}")
    return assignment
