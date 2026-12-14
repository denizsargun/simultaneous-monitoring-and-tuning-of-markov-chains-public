# Copyright (c) 2025-2026 Deniz Sargun
# SPDX-License-Identifier: AGPL-3.0-only

"""
Load and clean the GENIE BPC NSCLC CSVs the matrix chain reads.

Each raw CSV becomes one cleaned table in the work directory: text columns are
trimmed and upper-cased (the text "NAN" becomes missing), the listed numeric and
categorical columns get their dtypes, and tables with a day column get a copy
of it as t_days (days from diagnosis). The later steps read the parquet files
back, so the parquet round trip is part of the pipeline's behavior.

Per Tenet 3 every listed column is required, and a value that isn't a number
in a numeric column raises instead of becoming missing.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RawTableSpecification:
    """How one raw CSV becomes one cleaned table."""

    raw_file_name: str
    cleaned_file_name: str
    # pandas.read_csv's low_memory flag: pandas' setting (True) for the patient
    # CSV, False for the others
    read_csv_low_memory: bool
    numeric_column_names: List[str]
    categorical_column_names: List[str]
    # Numeric column copied to t_days, or None for a table without one
    day_column_name: Optional[str]


PATIENT_TABLE = RawTableSpecification(
    raw_file_name="patient_level_dataset.csv",
    cleaned_file_name="patient_level_nsclc.parquet",
    read_csv_low_memory=True,
    numeric_column_names=[
        "birth_year",
        "age_last_fu_yrs",
        "age_death_yrs",
        "n_cancers",
        "n_cancers_index",
        "n_regimens_pt",
        "n_imaging_reports_pt",
        "n_scans_ct_pt",
        "n_scans_mri_pt",
        "n_scans_pet_ct_pt",
        "n_path_reports_pt",
        "n_md_notes_pt",
        "n_cpt_pt",
        # days from birth
        "last_oncvisit_int",
        "last_alive_int",
        "hybrid_death_int",
        "dob_lastalive_int",
    ],
    categorical_column_names=[
        "cohort",
        "institution",
        "race_ethnicity",
        "naaccr_sex_code",
    ],
    day_column_name=None,
)
IMAGING_TABLE = RawTableSpecification(
    raw_file_name="imaging_level_dataset.csv",
    cleaned_file_name="imaging_level_nsclc.parquet",
    read_csv_low_memory=False,
    numeric_column_names=[
        "scan_number",
        "image_scan_int",
        "dx_scan_days",
        "dx_scan_mos",
        "dx_scan_yrs",
    ],
    categorical_column_names=[
        "cohort",
        "institution",
        "image_scan_type",
        "image_ca",
        "image_overall",
    ],
    day_column_name="dx_scan_days",
)
REGIMEN_TABLE = RawTableSpecification(
    raw_file_name="regimen_cancer_level_dataset.csv",
    cleaned_file_name="regimen_level_nsclc.parquet",
    read_csv_low_memory=False,
    numeric_column_names=[
        "ca_seq",
        "regimen_number",
        "regimen_number_within_cancer",
        "drugs_num",
        "dx_reg_start_int",
        "dx_reg_end_any_int",
        "dx_reg_end_all_int",
    ],
    categorical_column_names=["cohort", "institution", "drugs_ct_yn", "drugs_dc_ynu"],
    day_column_name="dx_reg_start_int",
)
# Medical oncologist assessments (MOA)
ONCOLOGIST_ASSESSMENT_TABLE = RawTableSpecification(
    raw_file_name="med_onc_note_level_dataset.csv",
    cleaned_file_name="moa_level_nsclc.parquet",
    read_csv_low_memory=False,
    numeric_column_names=[
        "md_visit_number",
        "dx_md_visit_days",
        "dx_md_visit_mos",
        "dx_md_visit_yrs",
    ],
    categorical_column_names=["cohort", "institution", "md_ca", "md_ca_status"],
    day_column_name="dx_md_visit_days",
)
PATHOLOGY_TABLE = RawTableSpecification(
    raw_file_name="pathology_report_level_dataset.csv",
    cleaned_file_name="pathology_level_nsclc.parquet",
    read_csv_low_memory=False,
    numeric_column_names=[
        "pdl1_perc",  # tumor proportion score (TPS), percent
        "pdl1_num",  # combined positive score (CPS)
        # PD-L1 test dates, days from birth
        "pdl1_prepaint",
        "pdl1_prepaint_2",
        "pdl1_prepaint_3",
    ],
    categorical_column_names=[
        "cohort",
        "institution",
        "pdl1_testing",
        "pdl1_test",
        "pdl1_test_2",
        "pdl1_test_3",
        "pdl1_sum",
    ],
    day_column_name=None,
)
RAW_TABLE_SPECIFICATIONS = [
    PATIENT_TABLE,
    IMAGING_TABLE,
    REGIMEN_TABLE,
    ONCOLOGIST_ASSESSMENT_TABLE,
    PATHOLOGY_TABLE,
]


def clean_text_columns(table: pd.DataFrame) -> pd.DataFrame:
    """Trim and upper-case every text column; the text "NAN" becomes missing."""
    for column_name in table.select_dtypes(include=["object"]).columns:
        table[column_name] = table[column_name].astype(str).str.strip().str.upper()
        table[column_name] = table[column_name].replace("NAN", np.nan)
    return table


def require_columns(
    table: pd.DataFrame, column_names: List[str], table_description: str
) -> None:
    """Raise if any of column_names is missing from table (Tenet 3)."""
    missing_column_names = [name for name in column_names if name not in table]
    if missing_column_names:
        raise KeyError(
            f"{table_description} lacks required columns {missing_column_names!r}"
        )


def load_raw_table(
    specification: RawTableSpecification,
    raw_data_directory: Path,
    work_directory: Path,
) -> None:
    """Clean one raw CSV and write it to the work directory as parquet."""
    if (
        specification.day_column_name is not None
        and specification.day_column_name not in specification.numeric_column_names
    ):
        raise ValueError(
            f"{specification.raw_file_name}: day column "
            f"{specification.day_column_name!r} must be a numeric column"
        )
    table = pd.read_csv(
        raw_data_directory / specification.raw_file_name,
        low_memory=specification.read_csv_low_memory,
    )
    table = clean_text_columns(table)
    require_columns(
        table,
        specification.numeric_column_names + specification.categorical_column_names,
        specification.raw_file_name,
    )
    for column_name in specification.numeric_column_names:
        table[column_name] = pd.to_numeric(table[column_name], errors="raise")
    for column_name in specification.categorical_column_names:
        table[column_name] = table[column_name].astype("category")
    if specification.day_column_name is not None:
        table["t_days"] = table[specification.day_column_name]

    cleaned_path = work_directory / specification.cleaned_file_name
    table.to_parquet(cleaned_path, index=False)
    logger.info(f"Saved {len(table)} rows to {cleaned_path}")


def load_raw_tables(raw_data_directory: Path, work_directory: Path) -> None:
    """Write every cleaned table the matrix chain reads to the work directory."""
    work_directory.mkdir(parents=True, exist_ok=True)
    for specification in RAW_TABLE_SPECIFICATIONS:
        load_raw_table(specification, raw_data_directory, work_directory)
