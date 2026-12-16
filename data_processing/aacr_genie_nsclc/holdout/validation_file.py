# Copyright (c) 2025-2026 Deniz Sargun
# SPDX-License-Identifier: AGPL-3.0-only

"""
The validation file of the dashboard's accuracy tab: for each patient fold, the
matrices refitted on the fold's training patients and aggregates of its
held-out patients.

For the stratification and patient-fold seed of the YAML's validation_file
section, each development fold is held out in turn; lockbox patients are in no
fold, so they enter neither side.

1. Training: the fold's training patients (the other development folds) go
   through the same transition pairs, count tables and maximum-likelihood fit
   as the full fit. The file holds the weekly P_0 and T per (category, action)
   in the dashboard's data-set layout, and the training count matrices that the
   baselines are built from (from-state only, and per category and action).
2. Held-out pairs: the fold's transition pairs, aggregated by category, action,
   from state, to state, interval in steps (pair_weeks) and step of the regimen
   at the first event (regimen_weeks), with their count.
3. Held-out overall survival: per (category, first-line action), weekly life
   tables of the fold's patients from the first-line start, with entry at that
   start and, separately, at the first sequencing report; their states at the
   first-line start; and the first-line durations of the training patients.

No record ID enters the file. It is derived from patient-level data, so per
Tenet 6 it is written to the git-ignored validation directory, and the
dashboard reads it locally.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from data_processing.aacr_genie_nsclc.count_transitions import (
    ACTION_BY_REGIMEN_CATEGORY,
    DEATH_STATE,
    STATES,
    STRATIFICATIONS,
    UNTREATED_ACTION,
    TransitionCounter,
    count_table,
    estimable_treated_pairs,
)
from data_processing.aacr_genie_nsclc.fit_additive_tuning_matrices import (
    DEATH_STATE_INDEX,
    STATE_INDEX,
    STATES_SHORT,
    FittingParameters,
    fit_matrices_from_count_tables,
)
from data_processing.aacr_genie_nsclc.holdout.splits import patient_fold_column_name
from data_processing.aacr_genie_nsclc.load_raw_tables import require_columns
from data_processing.aacr_genie_nsclc.regimen_categories import nccn_regimen_category

logger = logging.getLogger(__name__)

VALIDATION_FILE_FORMAT = "markov-chain-holdout-validation"
VALIDATION_FILE_FORMAT_VERSION = 1
VALIDATION_FILE_CONFIG_KEYS = {
    "stratification",
    "patient_fold_seed",
    "start_state_lookback_days",
    "file_name",
}
# Rule: a pair less than half a step apart is scored over this many steps (the
# simulator moves one step at a time); pair_weeks logs how many pairs it raises
MINIMUM_PAIR_WEEKS = 1
# Rule: an untreated pair's step of the regimen. The untreated kernel is P_0 at
# every step, so the step does not change its prediction.
UNTREATED_REGIMEN_WEEK = 0
UNKNOWN_START_STATE = "unknown"
START_STATES = [state for state in STATES if state != DEATH_STATE] + [
    UNKNOWN_START_STATE
]
FIRST_LINE_REGIMEN_NUMBER = 1
SEQUENCING_REPORT_FILE_NAME = "cancer_panel_test_level_dataset.csv"
# Days from diagnosis of the index cancer to a sequencing report
SEQUENCING_REPORT_DAY_COLUMN_NAME = "dx_cpt_rep_days"
ENTRY_RULES = {
    "first_line_start": "every patient is at risk from the first-line start",
    "first_sequencing_report": (
        "a patient is at risk from the first whole step after their first "
        "sequencing report (from the first-line start if the report came first); "
        "a patient who dies or is censored before entering is never at risk"
    ),
}
LIFE_TABLE_RULE = (
    "rows [week, entered, deaths, censored]: a patient entering at week e and "
    "leaving at week x is at risk in weeks e+1 to x; a death at day d after the "
    "first-line start is at week ceil(d / step), at least 1; a censoring at day d "
    "is at week floor(d / step)"
)


# ======================================================================
# Configuration (Tenet 3: every key required, unknown keys raise)
# ======================================================================


def validate_validation_file_config(
    validation_file_config: Any, split_parameters: Dict[str, Any]
) -> None:
    """Raise unless validation_file_config is a complete, valid section."""
    if not isinstance(validation_file_config, dict):
        raise ValueError(
            f"validation_file must be a mapping, got {validation_file_config!r}"
        )
    missing_keys = VALIDATION_FILE_CONFIG_KEYS - set(validation_file_config)
    if missing_keys:
        raise KeyError(f"validation_file lacks required keys {sorted(missing_keys)}")
    unknown_keys = set(validation_file_config) - VALIDATION_FILE_CONFIG_KEYS
    if unknown_keys:
        raise KeyError(f"validation_file has unknown keys {sorted(unknown_keys)}")
    if validation_file_config["stratification"] not in STRATIFICATIONS:
        raise ValueError(
            f"validation_file.stratification must be one of {list(STRATIFICATIONS)}, "
            f"got {validation_file_config['stratification']!r}"
        )
    if validation_file_config["patient_fold_seed"] not in (
        split_parameters["patient_folds"]["seeds"]
    ):
        raise ValueError(
            "validation_file.patient_fold_seed must be one of the drawn seeds "
            f"{split_parameters['patient_folds']['seeds']}, got "
            f"{validation_file_config['patient_fold_seed']!r}"
        )
    lookback_days = validation_file_config["start_state_lookback_days"]
    if (
        isinstance(lookback_days, bool)
        or not isinstance(lookback_days, int)
        or lookback_days < 0
    ):
        raise ValueError(
            "validation_file.start_state_lookback_days must be an integer >= 0, "
            f"got {lookback_days!r}"
        )
    file_name = validation_file_config["file_name"]
    if (
        not isinstance(file_name, str)
        or not file_name.endswith(".json")
        or Path(file_name).name != file_name
    ):
        raise ValueError(
            "validation_file.file_name must be a file name ending in .json, "
            f"got {file_name!r}"
        )


# ======================================================================
# Pairs
# ======================================================================


def pair_weeks(delta_days: pd.Series, simulation_interval_days: int) -> pd.Series:
    """Steps between a pair's two events: the nearest whole number (halves to even),
    at least MINIMUM_PAIR_WEEKS."""
    weeks = (delta_days / simulation_interval_days).round().astype(int)
    raised = weeks < MINIMUM_PAIR_WEEKS
    logger.info(
        f"{int(raised.sum())} of {len(weeks)} pairs are less than half a "
        f"{simulation_interval_days}-day step apart and are scored over "
        f"{MINIMUM_PAIR_WEEKS} step"
    )
    return weeks.clip(lower=MINIMUM_PAIR_WEEKS)


def regimen_weeks(pairs: pd.DataFrame, simulation_interval_days: int) -> pd.Series:
    """Whole steps from a treated pair's regimen start to its first event.

    UNTREATED_REGIMEN_WEEK for untreated pairs. Raises if a treated pair has no
    regimen start or starts before it.
    """
    is_untreated = pairs["action"] == UNTREATED_ACTION
    treated = pairs[~is_untreated]
    elapsed_steps = (
        treated["from_day"] - treated["regimen_start_day"]
    ) / simulation_interval_days
    if elapsed_steps.isna().any() or (elapsed_steps < 0).any():
        raise ValueError(
            f"{int(elapsed_steps.isna().sum() + (elapsed_steps < 0).sum())} treated "
            "pairs have no regimen start or start before it"
        )
    weeks = pd.Series(UNTREATED_REGIMEN_WEEK, index=pairs.index, dtype=int)
    weeks.loc[treated.index] = np.floor(elapsed_steps).astype(int)
    logger.info(
        f"{int(is_untreated.sum())} untreated pairs get step of regimen "
        f"{UNTREATED_REGIMEN_WEEK} (their kernel is P_0 at every step)"
    )
    return weeks


def held_out_pair_groups(pairs: pd.DataFrame) -> List[List[Any]]:
    """[category, action, from index, to index, steps, step of regimen, count] rows."""
    grouped = pairs.groupby(
        ["category", "action", "from_state", "to_state", "weeks", "regimen_week"]
    ).size()
    return [
        [
            category,
            action,
            STATE_INDEX[from_state],
            STATE_INDEX[to_state],
            int(weeks),
            int(regimen_week),
            int(count),
        ]
        for (
            category,
            action,
            from_state,
            to_state,
            weeks,
            regimen_week,
        ), count in grouped.items()
    ]


def count_matrix(pairs: pd.DataFrame) -> List[List[int]]:
    """Pair counts by from state (rows) and to state (columns)."""
    counts = np.zeros((len(STATES), len(STATES)), dtype=int)
    for (from_state, to_state), count in (
        pairs.groupby(["from_state", "to_state"]).size().items()
    ):
        counts[STATE_INDEX[from_state], STATE_INDEX[to_state]] = count
    return counts.tolist()


def cell_count_matrices(pairs: pd.DataFrame) -> Dict[str, Dict[str, List[List[int]]]]:
    """count_matrix of each (category, action), as {category: {action: counts}}."""
    matrices: Dict[str, Dict[str, List[List[int]]]] = {}
    for (category, action), cell_pairs in pairs.groupby(["category", "action"]):
        matrices.setdefault(category, {})[action] = count_matrix(cell_pairs)
    return matrices


def data_set_of(entries: List[Dict], simulation_interval_days: int) -> Dict[str, Any]:
    """Fitted entries in the dashboard's data-set layout (docs/README.md)."""
    cohorts: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        category = entry["category"]
        cohort = cohorts.setdefault(
            category,
            {
                "name": category,
                "P0": np.asarray(entry["P_0"]).round(6).tolist(),
                "treatments": {},
            },
        )
        if entry["action"] != UNTREATED_ACTION:
            cohort["treatments"][entry["action"]] = (
                np.asarray(entry["T"]).round(6).tolist()
            )
    return {
        "states": STATES,
        "states_short": STATES_SHORT,
        "interval_days": simulation_interval_days,
        "death_index": DEATH_STATE_INDEX,
        "cohort_order": list(cohorts),
        "cohorts": cohorts,
    }


# ======================================================================
# Overall survival
# ======================================================================


def first_line_regimens(
    raw_data_directory: Path, record_ids: set, simulation_interval_days: int
) -> pd.DataFrame:
    """record_id, first_line_action (missing if not modelled), first_line_start_day,
    first_line_weeks (missing for a regimen without an end), per patient with a
    first-line regimen."""
    regimens = pd.read_csv(
        raw_data_directory / "regimen_cancer_level_dataset.csv", low_memory=False
    )
    require_columns(
        regimens,
        [
            "record_id",
            "regimen_number_within_cancer",
            "regimen_drugs",
            "dx_reg_start_int",
            "dx_reg_end_all_int",
            "dx_reg_end_any_int",
        ],
        "regimen_cancer_level_dataset.csv",
    )
    first_lines = regimens[
        regimens["record_id"].isin(record_ids)
        & (regimens["regimen_number_within_cancer"] == FIRST_LINE_REGIMEN_NUMBER)
    ].copy()
    if first_lines["record_id"].duplicated().any():
        raise ValueError("A cohort patient has more than one first-line regimen")
    start_days = pd.to_numeric(first_lines["dx_reg_start_int"], errors="raise")
    # A regimen ends when all its drugs end, or else when any drug ends (as the
    # treatment windows of count_transitions)
    end_days = pd.to_numeric(first_lines["dx_reg_end_all_int"], errors="raise").fillna(
        pd.to_numeric(first_lines["dx_reg_end_any_int"], errors="raise")
    )
    if (end_days < start_days).any():
        raise ValueError(
            f"{int((end_days < start_days).sum())} first-line regimens end before "
            "they start"
        )
    return pd.DataFrame(
        {
            "record_id": first_lines["record_id"].to_numpy(),
            "first_line_action": first_lines["regimen_drugs"]
            .apply(nccn_regimen_category)
            .map(ACTION_BY_REGIMEN_CATEGORY)
            .to_numpy(),
            "first_line_start_day": start_days.to_numpy(),
            "first_line_weeks": (
                ((end_days - start_days) / simulation_interval_days).round()
            ).to_numpy(),
        }
    )


def first_sequencing_report_days(
    raw_data_directory: Path, record_ids: set
) -> pd.Series:
    """Days from diagnosis to each patient's first sequencing report; raises if a
    patient has none."""
    reports = pd.read_csv(
        raw_data_directory / SEQUENCING_REPORT_FILE_NAME, low_memory=False
    )
    require_columns(
        reports,
        ["record_id", SEQUENCING_REPORT_DAY_COLUMN_NAME],
        SEQUENCING_REPORT_FILE_NAME,
    )
    reports = reports[reports["record_id"].isin(record_ids)]
    report_days = (
        pd.to_numeric(reports[SEQUENCING_REPORT_DAY_COLUMN_NAME], errors="raise")
        .groupby(reports["record_id"])
        .min()
    )
    without_report = record_ids - set(report_days.dropna().index)
    if without_report:
        raise ValueError(
            f"{len(without_report)} cohort patients have no dated sequencing report"
        )
    return report_days


def start_states(
    assessment_events: pd.DataFrame,
    patients: pd.DataFrame,
    start_state_lookback_days: int,
) -> pd.Series:
    """Each patient's state at the first-line start: the state of their last
    assessment at most start_state_lookback_days before it (on the start day
    included), else UNKNOWN_START_STATE. Aligned with patients."""
    merged = patients[["record_id", "first_line_start_day"]].merge(
        assessment_events[["record_id", "t_days", "state"]], on="record_id", how="inner"
    )
    in_lookback = merged[
        (merged["t_days"] <= merged["first_line_start_day"])
        & (
            merged["t_days"]
            >= merged["first_line_start_day"] - start_state_lookback_days
        )
    ]
    last_state_by_record_id = (
        in_lookback.sort_values("t_days").groupby("record_id")["state"].last()
    )
    states = patients["record_id"].map(last_state_by_record_id)
    logger.info(
        f"{int(states.isna().sum())} of {len(states)} patients have no assessment in "
        f"the {start_state_lookback_days} days up to the first-line start: start "
        f"state {UNKNOWN_START_STATE!r}"
    )
    return states.fillna(UNKNOWN_START_STATE)


def life_table(
    entry_weeks: np.ndarray, exit_weeks: np.ndarray, died: np.ndarray
) -> Tuple[List[List[int]], int]:
    """(sparse [week, entered, deaths, censored] rows, patients never at risk).

    A patient entering at week e and leaving at week x is at risk in weeks e+1
    to x; one with x <= e is never at risk and is left out.
    """
    is_at_risk = exit_weeks > entry_weeks
    rows: Dict[int, List[int]] = {}
    for entry_week, exit_week, has_died in zip(
        entry_weeks[is_at_risk], exit_weeks[is_at_risk], died[is_at_risk]
    ):
        rows.setdefault(int(entry_week), [0, 0, 0])[0] += 1
        rows.setdefault(int(exit_week), [0, 0, 0])[1 if has_died else 2] += 1
    return [[week, *rows[week]] for week in sorted(rows)], int((~is_at_risk).sum())


def exit_weeks_of(
    exit_days: np.ndarray, died: np.ndarray, simulation_interval_days: int
) -> np.ndarray:
    """A death at day d is at week ceil(d / step), at least 1; a censoring at
    floor(d / step)."""
    steps = exit_days / simulation_interval_days
    return np.where(died, np.maximum(np.ceil(steps), 1), np.floor(steps)).astype(int)


def overall_survival_groups(
    held_out_patients: pd.DataFrame,
    training_patients: pd.DataFrame,
    simulation_interval_days: int,
) -> List[Dict[str, Any]]:
    """One entry per (category, first-line action) of the held-out patients."""
    groups = []
    for (category, action), group_patients in held_out_patients.groupby(
        ["category", "first_line_action"], sort=True
    ):
        died = group_patients["died"].to_numpy()
        exit_weeks = exit_weeks_of(
            group_patients["exit_days"].to_numpy(), died, simulation_interval_days
        )
        report_entry_weeks = np.ceil(
            np.maximum(group_patients["report_entry_days"].to_numpy(), 0)
            / simulation_interval_days
        ).astype(int)
        from_start_rows, never_at_risk_from_start = life_table(
            np.zeros(len(group_patients), dtype=int), exit_weeks, died
        )
        from_report_rows, never_at_risk_from_report = life_table(
            report_entry_weeks, exit_weeks, died
        )
        training_group = training_patients[
            (training_patients["category"] == category)
            & (training_patients["first_line_action"] == action)
        ]
        training_weeks = training_group["first_line_weeks"].dropna().astype(int)
        groups.append(
            {
                "category": category,
                "first_line_action": action,
                "life_table_from_first_line_start": from_start_rows,
                "never_at_risk_from_first_line_start": never_at_risk_from_start,
                "life_table_from_first_sequencing_report": from_report_rows,
                "never_at_risk_from_first_sequencing_report": (
                    never_at_risk_from_report
                ),
                "start_states": {
                    "held_out": [
                        int((group_patients["start_state"] == state).sum())
                        for state in START_STATES
                    ],
                    "training": [
                        int((training_group["start_state"] == state).sum())
                        for state in START_STATES
                    ],
                },
                "training_first_line_weeks": [
                    [int(weeks), int(count)]
                    for weeks, count in training_weeks.value_counts()
                    .sort_index()
                    .items()
                ],
                "training_first_line_open": int(
                    training_group["first_line_weeks"].isna().sum()
                ),
            }
        )
    return groups


# ======================================================================
# The file
# ======================================================================


def build_validation_file(
    raw_data_directory: Path,
    work_directory: Path,
    assignment: pd.DataFrame,
    split_parameters: Dict[str, Any],
    assignment_sha256: str,
    validation_file_config: Dict[str, Any],
    simulation_interval_days: int,
    fitting_parameters: FittingParameters,
) -> Dict[str, Any]:
    """The validation file's content (see the module docstring)."""
    validate_validation_file_config(validation_file_config, split_parameters)
    stratification = validation_file_config["stratification"]
    fold_column_name = patient_fold_column_name(
        validation_file_config["patient_fold_seed"]
    )
    counter = TransitionCounter(
        raw_data_directory, work_directory, stratification, None
    )
    cohort = counter.cohort()
    treated_pairs, untreated_pairs = counter.transition_pairs()
    pairs = pd.concat([treated_pairs, untreated_pairs], ignore_index=True)
    pairs["weeks"] = pair_weeks(pairs["delta_days"], simulation_interval_days)
    pairs["regimen_week"] = regimen_weeks(pairs, simulation_interval_days)

    record_ids = set(cohort["record_id"])
    patients = cohort[["record_id", "category", "os_dx_status", "tt_os_dx_days"]].merge(
        first_line_regimens(raw_data_directory, record_ids, simulation_interval_days),
        on="record_id",
        how="left",
    )
    patients["first_report_day"] = patients["record_id"].map(
        first_sequencing_report_days(raw_data_directory, record_ids)
    )
    is_modelled = (
        patients["first_line_action"].notna() & patients["first_line_start_day"].notna()
    )
    survival_patients = patients[is_modelled].copy()
    survival_patients["exit_days"] = pd.to_numeric(
        survival_patients["tt_os_dx_days"], errors="raise"
    ) - (survival_patients["first_line_start_day"])
    survival_patients["died"] = (
        survival_patients["os_dx_status"].astype(int).to_numpy() == 1
    )
    survival_patients["report_entry_days"] = (
        survival_patients["first_report_day"]
        - survival_patients["first_line_start_day"]
    )
    survival_patients["start_state"] = start_states(
        counter.assessment_events(record_ids),
        survival_patients,
        validation_file_config["start_state_lookback_days"],
    ).to_numpy()
    leaves_before_start = survival_patients["exit_days"] < 0
    survival_patients = survival_patients[~leaves_before_start]
    logger.info(
        f"Overall survival: {int((~is_modelled).sum())} patients without a modelled "
        f"first-line regimen and {int(leaves_before_start.sum())} who die or are "
        "censored before it starts are left out"
    )

    assignment_folds = assignment.set_index("record_id")[fold_column_name]
    folds = []
    for fold in sorted(int(fold) for fold in assignment_folds.dropna().unique()):
        held_out_record_ids = set(assignment_folds.index[assignment_folds == fold])
        training_record_ids = set(
            assignment_folds.index[
                assignment_folds.notna() & (assignment_folds != fold)
            ]
        )
        is_training_pair = pairs["record_id"].isin(training_record_ids)
        is_treated_pair = pairs["action"] != UNTREATED_ACTION
        training_treated_pairs = estimable_treated_pairs(
            stratification, pairs[is_training_pair & is_treated_pair]
        )
        training_untreated_pairs = pairs[is_training_pair & ~is_treated_pair]
        entries = fit_matrices_from_count_tables(
            count_table(training_untreated_pairs),
            count_table(training_treated_pairs),
            stratification,
            f"{stratification} fold {fold} training",
            simulation_interval_days,
            fitting_parameters,
        )
        held_out_pairs = pairs[pairs["record_id"].isin(held_out_record_ids)]
        folds.append(
            {
                "fold": fold,
                "training_patients": len(training_record_ids),
                "held_out_patients": len(held_out_record_ids),
                "matrices": data_set_of(entries, simulation_interval_days),
                "training_counts": {
                    "from_state": count_matrix(pairs[is_training_pair]),
                    "cells": cell_count_matrices(pairs[is_training_pair]),
                },
                "held_out_pairs": held_out_pair_groups(held_out_pairs),
                "overall_survival": overall_survival_groups(
                    survival_patients[
                        survival_patients["record_id"].isin(held_out_record_ids)
                    ],
                    survival_patients[
                        survival_patients["record_id"].isin(training_record_ids)
                    ],
                    simulation_interval_days,
                ),
            }
        )
        logger.info(
            f"Fold {fold}: {len(training_record_ids)} training and "
            f"{len(held_out_record_ids)} held-out patients, {len(held_out_pairs)} "
            "held-out pairs"
        )
    return {
        "format": VALIDATION_FILE_FORMAT,
        "format_version": VALIDATION_FILE_FORMAT_VERSION,
        "stratification": stratification,
        "split": {
            "patient_fold_seed": validation_file_config["patient_fold_seed"],
            "number_of_folds": len(folds),
            "assignment_sha256": assignment_sha256,
            "lockbox_patients_left_out": int(assignment["lockbox"].sum()),
        },
        "states": STATES,
        "states_short": STATES_SHORT,
        "death_index": DEATH_STATE_INDEX,
        "interval_days": simulation_interval_days,
        "start_states": START_STATES,
        "rules": {
            "pair_weeks": (
                "steps between a pair's events: the nearest whole number of "
                f"{simulation_interval_days}-day steps, at least {MINIMUM_PAIR_WEEKS}"
            ),
            "regimen_week": (
                "whole steps from a treated pair's regimen start to its first "
                f"event; {UNTREATED_REGIMEN_WEEK} for untreated pairs"
            ),
            "start_state_lookback_days": validation_file_config[
                "start_state_lookback_days"
            ],
            "life_table": LIFE_TABLE_RULE,
            "entry": ENTRY_RULES,
        },
        "folds": folds,
    }


def write_validation_file(content: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, separators=(",", ":")))
    logger.info(f"Wrote the validation file {path}")
