# Copyright (c) 2025-2026 Deniz Sargun
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests of the patient-level splits, on synthetic patients only (Tenet 6)."""

import json

import numpy as np
import pandas as pd
import pytest

from data_processing.aacr_genie_nsclc.holdout.splits import (
    SPLIT_PARAMETERS_FILE_NAME,
    attribute_at_draw_column_name,
    deal_into_parts,
    draw_and_store_assignment,
    load_assignment,
    patient_fold_column_name,
)

SPLIT_PARAMETERS = {
    "strata": ["category", "first_line_action_group", "overall_survival_status"],
    "lockbox": {"number_of_parts": 5, "seed": 7},
    "patient_folds": {"number_of_folds": 5, "seeds": [0, 1]},
}


def _synthetic_attributes(number_of_patients, seed):
    random_generator = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "record_id": [
                f"PATIENT-{index:04d}" for index in range(number_of_patients)
            ],
            "category": random_generator.choice(
                ["High", "Low", "Unknown"], number_of_patients
            ),
            "first_line_action_group": random_generator.choice(
                ["Chemo", "IO", "none"], number_of_patients
            ),
            "overall_survival_status": random_generator.choice(
                [0, 1], number_of_patients
            ),
        }
    )


def _drawn_and_loaded(attributes, splits_directory):
    expected_assignment_sha256 = draw_and_store_assignment(
        attributes, SPLIT_PARAMETERS, splits_directory
    )
    return expected_assignment_sha256, load_assignment(
        attributes, SPLIT_PARAMETERS, splits_directory, expected_assignment_sha256
    )


def test_dealing_is_deterministic_complete_and_balanced():
    attributes = _synthetic_attributes(503, seed=1)
    strata_column_names = SPLIT_PARAMETERS["strata"]
    parts = deal_into_parts(attributes, strata_column_names, 5, seed=3)
    assert parts.equals(deal_into_parts(attributes, strata_column_names, 5, seed=3))
    assert not parts.equals(deal_into_parts(attributes, strata_column_names, 5, seed=4))
    assert set(parts) == set(range(5))
    part_sizes = parts.value_counts()
    assert part_sizes.max() - part_sizes.min() <= 1
    counts_by_stratum = (
        attributes.assign(part=parts)
        .groupby(strata_column_names)["part"]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(columns=range(5), fill_value=0)
    )
    assert (counts_by_stratum.max(axis=1) - counts_by_stratum.min(axis=1)).max() <= 1


def test_dealing_does_not_depend_on_row_order():
    attributes = _synthetic_attributes(200, seed=2)
    shuffled_attributes = attributes.sample(frac=1, random_state=5)
    strata_column_names = SPLIT_PARAMETERS["strata"]
    parts = deal_into_parts(attributes, strata_column_names, 5, seed=0)
    shuffled_parts = deal_into_parts(
        shuffled_attributes, strata_column_names, 5, seed=0
    )
    assert dict(zip(attributes["record_id"], parts)) == dict(
        zip(shuffled_attributes["record_id"], shuffled_parts)
    )


def test_missing_stratum_value_raises():
    attributes = _synthetic_attributes(100, seed=7)
    attributes.loc[3, "category"] = None
    with pytest.raises(ValueError, match="Missing values"):
        deal_into_parts(attributes, SPLIT_PARAMETERS["strata"], 5, seed=0)


def test_no_training_or_test_set_reaches_the_lockbox(tmp_path):
    _, assignment = _drawn_and_loaded(_synthetic_attributes(400, seed=3), tmp_path)
    is_lockbox = assignment["lockbox"]
    assert is_lockbox.sum() == 80
    for seed in SPLIT_PARAMETERS["patient_folds"]["seeds"]:
        folds = assignment[patient_fold_column_name(seed)]
        assert set(folds.dropna()) == set(range(5))
        fold_sizes = folds.value_counts()
        assert fold_sizes.max() - fold_sizes.min() <= 1
        for fold in range(5):
            assert not is_lockbox[folds == fold].any()
            assert not is_lockbox[folds != fold].any()


def test_relabelled_patients_keep_their_folds(tmp_path):
    attributes = _synthetic_attributes(300, seed=4)
    expected_assignment_sha256, drawn_assignment = _drawn_and_loaded(
        attributes, tmp_path
    )
    loaded_assignment = load_assignment(
        attributes.assign(category="High"),
        SPLIT_PARAMETERS,
        tmp_path,
        expected_assignment_sha256,
    )
    pd.testing.assert_frame_equal(drawn_assignment, loaded_assignment)
    assert (
        loaded_assignment[attribute_at_draw_column_name("category")]
        .reset_index(drop=True)
        .equals(attributes["category"])
    )


def test_an_assignment_is_never_redrawn(tmp_path):
    attributes = _synthetic_attributes(300, seed=5)
    expected_assignment_sha256, _ = _drawn_and_loaded(attributes, tmp_path)
    with pytest.raises(FileExistsError, match="never redrawn"):
        draw_and_store_assignment(attributes, SPLIT_PARAMETERS, tmp_path)
    with pytest.raises(FileNotFoundError, match="never redrawn"):
        load_assignment(
            attributes,
            SPLIT_PARAMETERS,
            tmp_path / "elsewhere",
            expected_assignment_sha256,
        )
    with pytest.raises(ValueError, match="not the drawn assignment"):
        load_assignment(attributes, SPLIT_PARAMETERS, tmp_path, "0" * 64)


def test_changed_parameters_or_patients_raise(tmp_path):
    attributes = _synthetic_attributes(300, seed=6)
    expected_assignment_sha256, _ = _drawn_and_loaded(attributes, tmp_path)
    changed_split_parameters = {
        **SPLIT_PARAMETERS,
        "lockbox": {"number_of_parts": 5, "seed": 8},
    }
    with pytest.raises(ValueError, match="split parameters differ"):
        load_assignment(
            attributes, changed_split_parameters, tmp_path, expected_assignment_sha256
        )
    with pytest.raises(ValueError, match="patients differ"):
        load_assignment(
            attributes.iloc[1:], SPLIT_PARAMETERS, tmp_path, expected_assignment_sha256
        )


def test_retired_stored_parameters_are_ignored_and_others_still_raise(tmp_path):
    # The draw of 2026-10-30 stored institution_folds, dropped since
    attributes = _synthetic_attributes(300, seed=8)
    expected_assignment_sha256, drawn_assignment = _drawn_and_loaded(
        attributes, tmp_path
    )
    split_parameters_path = tmp_path / SPLIT_PARAMETERS_FILE_NAME
    stored_split_parameters = json.loads(split_parameters_path.read_text())
    split_parameters_path.write_text(
        json.dumps(
            {
                **stored_split_parameters,
                "institution_folds": {
                    "test_institutions": ["A", "B"],
                    "training_only_institutions": ["C"],
                },
            }
        )
    )
    loaded_assignment = load_assignment(
        attributes, SPLIT_PARAMETERS, tmp_path, expected_assignment_sha256
    )
    pd.testing.assert_frame_equal(drawn_assignment, loaded_assignment)
    split_parameters_path.write_text(
        json.dumps({**stored_split_parameters, "unknown_split": {}})
    )
    with pytest.raises(ValueError, match="split parameters differ"):
        load_assignment(
            attributes, SPLIT_PARAMETERS, tmp_path, expected_assignment_sha256
        )
