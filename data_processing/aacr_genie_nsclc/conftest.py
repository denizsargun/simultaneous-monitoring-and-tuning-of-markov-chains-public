# Copyright (c) 2025-2026 Deniz Sargun
# SPDX-License-Identifier: AGPL-3.0-only

"""Synthetic patients for the tests of this package (Tenet 6: no real data)."""

import pandas as pd
import pytest

from data_processing.aacr_genie_nsclc.count_transitions import (
    AGE_AT_DIAGNOSIS_COLUMN_NAME,
    REGIMEN_DRUG_COLUMN_NAMES,
)
from data_processing.aacr_genie_nsclc.pdl1_categories import UNKNOWN_PDL1_CATEGORY

# record_id: (number of cancers, stage, PD-L1 category, first regimen drug, age
# at diagnosis in years)
SYNTHETIC_PATIENTS = {
    "PATIENT-1": (1, "Stage IV", "≥50%", "Osimertinib", 70.0),
    "PATIENT-2": (1, "Stage IV", "<1%", "Carboplatin", 64.99),
    "PATIENT-3": (1, "Stage IV", UNKNOWN_PDL1_CATEGORY, "Carboplatin", 50.0),
    "PATIENT-4": (1, "Stage III", "1-49%", "Carboplatin", 65.0),
    "PATIENT-5": (2, "Stage IV", "≥50%", "Carboplatin", 65.0),
    "PATIENT-6": (1, "Stage IV", "1-49%", "Carboplatin", 65.0),
    "PATIENT-7": (1, "Stage IV", UNKNOWN_PDL1_CATEGORY, "Osimertinib", 40.0),
    "PATIENT-8": (1, "Stage IV", "≥50%", "Carboplatin", 66.0),
}


@pytest.fixture
def synthetic_directories(tmp_path):
    """Raw and work directories with the tables TransitionCounter.cohort reads."""
    raw_data_directory = tmp_path / "raw"
    work_directory = tmp_path / "work"
    raw_data_directory.mkdir()
    work_directory.mkdir()
    record_ids = list(SYNTHETIC_PATIENTS)
    (
        numbers_of_cancers,
        stages,
        pdl1_categories,
        first_regimen_drugs,
        ages_years,
    ) = zip(*SYNTHETIC_PATIENTS.values())
    pd.DataFrame({"record_id": record_ids, "n_cancers": numbers_of_cancers}).to_parquet(
        work_directory / "patient_level_nsclc.parquet", index=False
    )
    pd.DataFrame(
        {
            "record_id": record_ids,
            "stage_dx": stages,
            "os_dx_status": 0,
            "tt_os_dx_days": 400,
            AGE_AT_DIAGNOSIS_COLUMN_NAME: ages_years,
        }
    ).to_csv(raw_data_directory / "cancer_level_dataset_index.csv", index=False)
    pd.DataFrame(
        {"record_id": record_ids, "pdl1_category": pdl1_categories}
    ).to_parquet(work_directory / "pdl1_features_nsclc.parquet", index=False)
    regimens = pd.DataFrame(
        {column_name: "" for column_name in REGIMEN_DRUG_COLUMN_NAMES},
        index=range(len(record_ids)),
    )
    regimens.insert(0, "record_id", record_ids)
    regimens["regimen_drugs"] = first_regimen_drugs
    regimens.to_parquet(work_directory / "regimen_level_nsclc.parquet", index=False)
    return raw_data_directory, work_directory
