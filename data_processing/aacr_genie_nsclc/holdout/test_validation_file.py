# Copyright (c) 2025-2026 Deniz Sargun
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests of the validation file's building blocks, on synthetic data only (Tenet 6)."""

import numpy as np
import pandas as pd
import pytest

from data_processing.aacr_genie_nsclc.holdout.validation_file import (
    UNTREATED_REGIMEN_WEEK,
    exit_weeks_of,
    held_out_pair_groups,
    life_table,
    pair_weeks,
    regimen_weeks,
    validate_validation_file_config,
)

SPLIT_PARAMETERS = {"patient_folds": {"number_of_folds": 5, "seeds": [0]}}
CONFIG = {
    "stratification": "targ_pdl1",
    "patient_fold_seed": 0,
    "start_state_lookback_days": 90,
    "file_name": "validation.json",
}


def test_pair_weeks_round_to_whole_steps_with_a_minimum_of_one():
    weeks = pair_weeks(pd.Series([0.0, 3.0, 4.0, 10.0, 11.0, 70.0]), 7)
    assert weeks.tolist() == [1, 1, 1, 1, 2, 10]


def test_regimen_weeks_count_whole_steps_from_the_regimen_start():
    pairs = pd.DataFrame(
        {
            "action": ["Chemo", "Chemo", "None"],
            "from_day": [100.0, 120.0, 50.0],
            "regimen_start_day": [100.0, 106.0, np.nan],
        }
    )
    assert regimen_weeks(pairs, 7).tolist() == [0, 2, UNTREATED_REGIMEN_WEEK]


def test_a_treated_pair_before_its_regimen_start_raises():
    pairs = pd.DataFrame(
        {"action": ["IO"], "from_day": [10.0], "regimen_start_day": [20.0]}
    )
    with pytest.raises(ValueError, match="start before it"):
        regimen_weeks(pairs, 7)


def test_exit_weeks_round_deaths_up_and_censorings_down():
    weeks = exit_weeks_of(
        np.array([0.0, 8.0, 8.0, 14.0]), np.array([True, True, False, False]), 7
    )
    assert weeks.tolist() == [1, 2, 1, 2]


def test_life_table_counts_entries_deaths_censorings_and_patients_never_at_risk():
    rows, never_at_risk = life_table(
        np.array([0, 0, 2, 3]),
        np.array([3, 5, 2, 6]),
        np.array([True, False, True, False]),
    )
    assert never_at_risk == 1
    assert rows == [[0, 2, 0, 0], [3, 1, 1, 0], [5, 0, 0, 1], [6, 0, 0, 1]]


def test_held_out_pairs_are_aggregated_without_record_ids():
    pairs = pd.DataFrame(
        {
            "record_id": ["PATIENT-1", "PATIENT-2", "PATIENT-2"],
            "category": ["High"] * 3,
            "action": ["Chemo"] * 3,
            "from_state": ["Progress", "Progress", "Disease Control"],
            "to_state": ["Death", "Death", "Progress"],
            "weeks": [2, 2, 1],
            "regimen_week": [0, 0, 4],
        }
    )
    groups = held_out_pair_groups(pairs)
    assert sorted(groups) == sorted(
        [["High", "Chemo", 0, 2, 2, 0, 2], ["High", "Chemo", 1, 0, 1, 4, 1]]
    )
    assert "PATIENT" not in str(groups)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"stratification": "unknown"}, "stratification"),
        ({"patient_fold_seed": 3}, "patient_fold_seed"),
        ({"start_state_lookback_days": -1}, "start_state_lookback_days"),
        ({"file_name": "elsewhere/validation.json"}, "file_name"),
        ({"other": 1}, "unknown keys"),
    ],
)
def test_an_invalid_validation_file_section_raises(change, message):
    with pytest.raises((ValueError, KeyError), match=message):
        validate_validation_file_config({**CONFIG, **change}, SPLIT_PARAMETERS)


def test_a_missing_validation_file_key_raises():
    config = {key: value for key, value in CONFIG.items() if key != "file_name"}
    with pytest.raises(KeyError, match="lacks required keys"):
        validate_validation_file_config(config, SPLIT_PARAMETERS)
