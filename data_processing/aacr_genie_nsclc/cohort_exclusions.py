# Copyright (c) 2025-2026 Deniz Sargun
# SPDX-License-Identifier: AGPL-3.0-only

"""
Cohort exclusions: named sets of patients left out of the cohort before any
transition is counted.

A cohort exclusion is read from a text file of GENIE record IDs, one per line;
blank lines and lines starting with COMMENT_PREFIX are skipped. The IDs are
patient-level, so per Tenet 6 a file inside this repository must be git-ignored
(run_pipeline checks), and errors give counts and line numbers, never IDs. Per
Tenet 3 an empty file or a repeated ID raises here, and a listed patient outside
the single-cancer Stage IV cohort raises in TransitionCounter.cohort.

Each cohort exclusion names the stratifications fitted again without its
patients. Such a fit is the matrix set <stratification>_wo_<exclusion name>: its
count tables and its matrix file carry that name instead of the
stratification's.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import FrozenSet, Optional, Tuple

COMMENT_PREFIX = "#"
# Exclusion names become part of file names
COHORT_EXCLUSION_NAME_PATTERN = re.compile(r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*")


@dataclass(frozen=True)
class CohortExclusion:
    """Patients left out of the cohort before any transition is counted."""

    name: str
    record_ids: FrozenSet[str]
    # The stratifications fitted again without these patients
    stratifications: Tuple[str, ...]


def read_cohort_exclusion(
    name: str, record_ids_path: Path, stratifications: Tuple[str, ...]
) -> CohortExclusion:
    """The cohort exclusion named name, read from its record ID file."""
    if not COHORT_EXCLUSION_NAME_PATTERN.fullmatch(name):
        raise ValueError(
            f"Cohort exclusion name {name!r} must be words of letters and digits "
            "joined by single underscores"
        )
    if not stratifications:
        raise ValueError(f"Cohort exclusion {name!r} names no stratifications")
    record_ids_by_line_number = {
        line_number: line.strip()
        for line_number, line in enumerate(
            record_ids_path.read_text().splitlines(), start=1
        )
        if line.strip() and not line.strip().startswith(COMMENT_PREFIX)
    }
    if not record_ids_by_line_number:
        raise ValueError(f"Cohort exclusion {name!r}: {record_ids_path} lists no IDs")
    record_ids = list(record_ids_by_line_number.values())
    repeated_line_numbers = [
        line_number
        for line_number, record_id in record_ids_by_line_number.items()
        if record_ids.count(record_id) > 1
    ]
    if repeated_line_numbers:
        raise ValueError(
            f"Cohort exclusion {name!r}: {record_ids_path} repeats IDs on lines "
            f"{repeated_line_numbers}"
        )
    return CohortExclusion(
        name=name, record_ids=frozenset(record_ids), stratifications=stratifications
    )


def name_of_matrix_set(
    stratification: str, cohort_exclusion: Optional[CohortExclusion]
) -> str:
    """The stratification's name, or <stratification>_wo_<exclusion name>."""
    if cohort_exclusion is None:
        return stratification
    return f"{stratification}_wo_{cohort_exclusion.name}"
