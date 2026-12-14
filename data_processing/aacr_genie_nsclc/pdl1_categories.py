# Copyright (c) 2025-2026 Deniz Sargun
# SPDX-License-Identifier: AGPL-3.0-only

"""
PD-L1 category per patient, from the pathology reports.

Reads pathology_level_nsclc.parquet from the work directory and writes
pdl1_features_nsclc.parquet with one row per patient who has a pathology
report:

    record_id, ca_seq (always 1), pdl1_category ('<1%', '1-49%', '≥50%' or
    'unknown'), pdl1_value, pdl1_source ('TPS', 'CPS', 'binary' or 'unknown'),
    pdl1_test_type, pdl1_test_date_dob (days from birth), pdl1_tested

A report records up to three PD-L1 tests. The first test a patient has is
used (known issue, see _recorded_pdl1_tests); its result is read from the tumor proportion score (TPS), else the
combined positive score (CPS), else the binary pdl1_positive_any field. A
patient with no test is 'unknown' and untested; a test without any result is
'unknown' but tested.
"""

import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

UNKNOWN_PDL1_CATEGORY = "unknown"
# Column suffixes of a report's first, second and third PD-L1 test
PDL1_TEST_COLUMN_SUFFIXES = ["", "_2", "_3"]
# Every pathology report is assumed to belong to the index cancer
INDEX_CANCER_SEQUENCE_NUMBER = 1


def tumor_proportion_score_category(tumor_proportion_score: float) -> str:
    """'<1%', '1-49%' or '≥50%' for a TPS in percent."""
    if tumor_proportion_score < 1:
        return "<1%"
    if tumor_proportion_score < 50:
        return "1-49%"
    return "≥50%"


def combined_positive_score_category(combined_positive_score: float) -> str:
    """'<1', '1-49' or '≥50' for a CPS.

    Known issue: these labels lack the '%' of the
    TPS labels, so the stratifications don't recognize them and raise. No
    patient in this data set has a CPS without a TPS.
    """
    if combined_positive_score < 1:
        return "<1"
    if combined_positive_score < 50:
        return "1-49"
    return "≥50"


def _recorded_pdl1_tests(patient_reports: pd.DataFrame) -> List[Dict]:
    """Each recorded PD-L1 test of one patient, read from its first report.

    Known issue: the first report whose pdl1_yn is not missing is used, and
    pdl1_yn 'NO' (this report records no PD-L1) counts, so a later report's
    result is hidden. Every T-/PDL1-Unknown patient has a first report of 'NO',
    and 123 of them have a report with pdl1_yn 'YES' (see the README).
    """
    recorded_tests = []
    for column_suffix in PDL1_TEST_COLUMN_SUFFIXES:
        reports_with_test = patient_reports[
            patient_reports[f"pdl1_yn{column_suffix}"].notna()
        ]
        if reports_with_test.empty:
            continue
        report = reports_with_test.iloc[0]
        recorded_tests.append(
            {
                "tumor_proportion_score": report[f"pdl1_perc{column_suffix}"],
                "combined_positive_score": report[f"pdl1_num{column_suffix}"],
                # Only the first test has a binary positive / negative field
                "binary_result": (
                    report["pdl1_positive_any"] if column_suffix == "" else np.nan
                ),
                "test_type": report[f"pdl1_test{column_suffix}"],
                "test_date_days_from_birth": report[f"pdl1_prepaint{column_suffix}"],
            }
        )
    return recorded_tests


def pdl1_category_by_patient(pathology_reports: pd.DataFrame) -> pd.DataFrame:
    """One row per patient with a pathology report (see the module docstring)."""
    patient_rows = []
    for record_id, patient_reports in pathology_reports.groupby("record_id"):
        recorded_tests = _recorded_pdl1_tests(patient_reports)
        if not recorded_tests:
            patient_rows.append(
                {
                    "record_id": record_id,
                    "ca_seq": INDEX_CANCER_SEQUENCE_NUMBER,
                    "pdl1_category": UNKNOWN_PDL1_CATEGORY,
                    "pdl1_value": np.nan,
                    "pdl1_source": "unknown",
                    "pdl1_test_type": "unknown",
                    "pdl1_test_date_dob": np.nan,
                    "pdl1_tested": False,
                }
            )
            continue

        # Known issue: the first recorded test is
        # used, not the latest one before treatment.
        test = recorded_tests[0]
        if pd.notna(test["tumor_proportion_score"]):
            pdl1_category = tumor_proportion_score_category(
                test["tumor_proportion_score"]
            )
            pdl1_value = test["tumor_proportion_score"]
            pdl1_source = "TPS"
        elif pd.notna(test["combined_positive_score"]):
            pdl1_category = combined_positive_score_category(
                test["combined_positive_score"]
            )
            pdl1_value = test["combined_positive_score"]
            pdl1_source = "CPS"
        elif pd.notna(test["binary_result"]):
            # Known issue: the loader has
            # upper-cased this field to 'YES' / 'NO', so the 'Yes' test never
            # matches and every binary result becomes '<1%' (182 patients, at
            # least 17 of them positive). A matching '≥1%' label would also be
            # unknown to the stratifications.
            pdl1_category = "≥1%" if test["binary_result"] == "Yes" else "<1%"
            pdl1_value = 1.0 if test["binary_result"] == "Yes" else 0.0
            pdl1_source = "binary"
        else:
            # Tested, but no result recorded
            pdl1_category = UNKNOWN_PDL1_CATEGORY
            pdl1_value = np.nan
            pdl1_source = "unknown"

        patient_rows.append(
            {
                "record_id": record_id,
                "ca_seq": INDEX_CANCER_SEQUENCE_NUMBER,
                "pdl1_category": pdl1_category,
                "pdl1_value": pdl1_value,
                "pdl1_source": pdl1_source,
                "pdl1_test_type": test["test_type"],
                "pdl1_test_date_dob": test["test_date_days_from_birth"],
                "pdl1_tested": True,
            }
        )
    return pd.DataFrame(patient_rows)


def write_pdl1_categories(work_directory: Path) -> None:
    """Read the pathology table from the work directory; write PD-L1 per patient."""
    pathology_reports = pd.read_parquet(
        work_directory / "pathology_level_nsclc.parquet"
    )
    pdl1_categories = pdl1_category_by_patient(pathology_reports)
    pdl1_path = work_directory / "pdl1_features_nsclc.parquet"
    pdl1_categories.to_parquet(pdl1_path, index=False)
    logger.info(f"Saved PD-L1 categories of {len(pdl1_categories)} patients")
