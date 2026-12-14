# Copyright (c) 2025-2026 Deniz Sargun
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests of the cohort exclusions, on synthetic patients only (Tenet 6)."""

import pytest

from data_processing.aacr_genie_nsclc.cohort_exclusions import (
    CohortExclusion,
    name_of_matrix_set,
    read_cohort_exclusion,
)
from data_processing.aacr_genie_nsclc.count_transitions import TransitionCounter
from data_processing.aacr_genie_nsclc.run_pipeline import _cohort_exclusions

# The synthetic patients and the synthetic_directories fixture are in conftest.py


def _write_lines(path, lines):
    path.write_text("".join(f"{line}\n" for line in lines))
    return path


def _counted_record_ids(synthetic_directories, stratification, record_ids):
    cohort_exclusion = CohortExclusion(
        name="test",
        record_ids=frozenset(record_ids),
        stratifications=(stratification,),
    )
    counted = TransitionCounter(
        *synthetic_directories, stratification, cohort_exclusion
    ).counted_cohort()
    return set(counted["record_id"])


def _exclusion_config(record_ids_path, **overrides):
    config = {"record_ids": str(record_ids_path), "stratifications": ["targ_pdl1"]}
    config.update(overrides)
    return {"some_set": config}


def test_read_cohort_exclusion_skips_blank_and_comment_lines(tmp_path):
    record_ids_path = _write_lines(
        tmp_path / "ids.txt", ["# a comment", "", "  PATIENT-1  ", "PATIENT-2"]
    )
    cohort_exclusion = read_cohort_exclusion(
        "Some_Set_2", record_ids_path, ("targ_pdl1",)
    )
    assert cohort_exclusion == CohortExclusion(
        name="Some_Set_2",
        record_ids=frozenset({"PATIENT-1", "PATIENT-2"}),
        stratifications=("targ_pdl1",),
    )


def test_read_cohort_exclusion_raises_without_a_stratification(tmp_path):
    with pytest.raises(ValueError, match="names no stratifications"):
        read_cohort_exclusion(
            "some_set", _write_lines(tmp_path / "ids.txt", ["PATIENT-1"]), ()
        )


@pytest.mark.parametrize(
    "lines, message",
    [
        (["# only a comment", ""], "lists no IDs"),
        (["PATIENT-1", "PATIENT-2", "PATIENT-1"], "repeats"),
    ],
)
def test_read_cohort_exclusion_raises_on_empty_or_repeated_ids(
    tmp_path, lines, message
):
    with pytest.raises(ValueError, match=message):
        read_cohort_exclusion(
            "some_set", _write_lines(tmp_path / "ids.txt", lines), ("targ_pdl1",)
        )


@pytest.mark.parametrize("name", ["", "trailing_", "double__underscore", "a-b", "a b"])
def test_read_cohort_exclusion_raises_on_bad_names(tmp_path, name):
    with pytest.raises(ValueError, match="words of letters and digits"):
        read_cohort_exclusion(
            name, _write_lines(tmp_path / "ids.txt", ["PATIENT-1"]), ("targ_pdl1",)
        )


def test_read_cohort_exclusion_reports_repeats_by_line_number_not_by_id(tmp_path):
    lines = ["# a comment", "PATIENT-1", "PATIENT-2", "PATIENT-1"]
    with pytest.raises(ValueError, match=r"repeats IDs on lines \[2, 4\]") as raised:
        read_cohort_exclusion(
            "some_set", _write_lines(tmp_path / "ids.txt", lines), ("targ_pdl1",)
        )
    assert "PATIENT" not in str(raised.value)


def test_name_of_matrix_set():
    cohort_exclusion = CohortExclusion(
        name="12_outliers", record_ids=frozenset({"P"}), stratifications=("targ_pdl1",)
    )
    assert name_of_matrix_set("targ_pdl1", None) == "targ_pdl1"
    assert (
        name_of_matrix_set("targ_pdl1", cohort_exclusion) == "targ_pdl1_wo_12_outliers"
    )


def test_cohort_exclusions_config(tmp_path):
    record_ids_path = _write_lines(tmp_path / "ids.txt", ["PATIENT-1"])
    assert _cohort_exclusions({}) == []
    assert _cohort_exclusions(_exclusion_config(record_ids_path)) == [
        CohortExclusion(
            name="some_set",
            record_ids=frozenset({"PATIENT-1"}),
            stratifications=("targ_pdl1",),
        )
    ]
    with pytest.raises(ValueError, match="must be a mapping of names to sections"):
        _cohort_exclusions(None)
    with pytest.raises(TypeError, match="must be a mapping with record_ids"):
        _cohort_exclusions({"some_set": str(record_ids_path)})
    with pytest.raises(KeyError, match="Unknown cohort_exclusions.some_set keys"):
        _cohort_exclusions(_exclusion_config(record_ids_path, unknown=1))
    with pytest.raises(KeyError, match="record_ids"):
        _cohort_exclusions({"some_set": {"stratifications": ["targ_pdl1"]}})
    with pytest.raises(TypeError, match="record_ids must be a file path"):
        _cohort_exclusions(_exclusion_config(record_ids_path, record_ids=1))
    with pytest.raises(ValueError, match="stratifications must be a non-empty list"):
        _cohort_exclusions(_exclusion_config(record_ids_path, stratifications=[]))
    with pytest.raises(ValueError, match="Unknown cohort_exclusions.some_set"):
        _cohort_exclusions(
            _exclusion_config(record_ids_path, stratifications=["no_such_split"])
        )
    with pytest.raises(FileNotFoundError):
        _cohort_exclusions(_exclusion_config(tmp_path / "missing.txt"))


def test_cohort_exclusions_config_raises_on_a_file_git_does_not_ignore():
    # A tracked file of this repository (run from the repository root)
    with pytest.raises(ValueError, match="not ignored by git"):
        _cohort_exclusions(_exclusion_config("README.md"))


def test_counted_cohort_without_an_exclusion(synthetic_directories):
    counted = TransitionCounter(
        *synthetic_directories, "targ_pdl1", None
    ).counted_cohort()
    assert set(counted["record_id"]) == {
        "PATIENT-1",
        "PATIENT-2",
        "PATIENT-3",
        "PATIENT-6",
        "PATIENT-7",
        "PATIENT-8",
    }


def test_counted_cohort_leaves_out_the_listed_patients(synthetic_directories):
    assert _counted_record_ids(
        synthetic_directories, "targ_pdl1", {"PATIENT-2", "PATIENT-3"}
    ) == {"PATIENT-1", "PATIENT-6", "PATIENT-7", "PATIENT-8"}


def test_counted_cohort_leaves_out_patients_outside_the_stratification(
    synthetic_directories,
):
    # PATIENT-3 is PD-L1 untested, so pdl1_high leaves them out anyway
    assert _counted_record_ids(
        synthetic_directories, "pdl1_high", {"PATIENT-2", "PATIENT-3"}
    ) == {"PATIENT-1", "PATIENT-6", "PATIENT-8"}


@pytest.mark.parametrize("record_id", ["PATIENT-4", "PATIENT-5", "PATIENT-9"])
def test_counted_cohort_raises_on_a_patient_outside_the_stage_four_cohort(
    synthetic_directories, record_id
):
    with pytest.raises(ValueError, match="not single-cancer Stage IV") as raised:
        _counted_record_ids(synthetic_directories, "targ_pdl1", {record_id})
    assert record_id not in str(raised.value)
