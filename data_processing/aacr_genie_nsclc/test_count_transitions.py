# Copyright (c) 2025-2026 Deniz Sargun
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests of the PD-L1 level by age stratification and of the unfitted-action rule.

On synthetic patients only (Tenet 6); see conftest.py.
"""

import pandas as pd
import pytest

from data_processing.aacr_genie_nsclc.count_transitions import (
    AGE_AT_DIAGNOSIS_COLUMN_NAME,
    STRATIFICATIONS,
    TransitionCounter,
    age_groups,
    count_table,
    estimable_treated_pairs,
    without_unestimable_actions,
)

# (category, action, from state, to state): IO never leaves Disease Control
PAIRS_WITH_AN_UNESTIMABLE_ACTION = [
    ("A", "Chemo", "Progress", "Disease Control"),
    ("A", "Chemo", "Disease Control", "Death"),
    ("A", "IO", "Progress", "Progress"),
]


def _pairs(rows):
    """(category, action, from state, to state) rows as consecutive event pairs."""
    return pd.DataFrame(
        rows, columns=["category", "action", "from_state", "to_state"]
    ).assign(record_id="PATIENT-1", delta_days=7.0)


def test_three_levels_age65_categories(synthetic_directories):
    cohort = TransitionCounter(
        *synthetic_directories, "targ_pdl1_three_levels_age65", None
    ).cohort()
    # Every cohort patient has a category: PATIENT-3 has no PD-L1 result and no
    # targetable driver, PATIENT-7 has a driver and no result. PATIENT-4 and
    # PATIENT-5 are not single-cancer Stage IV patients.
    assert dict(zip(cohort["record_id"], cohort["category"])) == {
        "PATIENT-1": "Targetable+ | >=65",
        "PATIENT-2": "T-/PDL1-0 | <65",
        "PATIENT-3": "T-/PDL1-Unknown | <65",
        "PATIENT-6": "T-/PDL1-1-49 | >=65",
        "PATIENT-7": "Targetable+ | <65",
        "PATIENT-8": "T-/PDL1-50+ | >=65",
    }
    assert set(cohort["category"]) <= set(
        STRATIFICATIONS["targ_pdl1_three_levels_age65"]["categories"]
    )


def test_age_groups_split_at_the_threshold():
    ages = pd.DataFrame({AGE_AT_DIAGNOSIS_COLUMN_NAME: [64.99, 65.0, 80.0]})
    assert list(age_groups(ages)) == ["<65", ">=65", ">=65"]


def test_age_groups_raise_on_a_missing_age():
    ages = pd.DataFrame({AGE_AT_DIAGNOSIS_COLUMN_NAME: [70.0, float("nan")]})
    with pytest.raises(ValueError, match="no age group"):
        age_groups(ages)


def test_without_unestimable_actions_drops_only_actions_missing_a_live_state():
    pairs = _pairs(
        [
            ("A", "Chemo", "Progress", "Disease Control"),
            ("A", "Chemo", "Disease Control", "Death"),
            ("A", "IO", "Progress", "Progress"),
            ("B", "IO", "Disease Control", "Progress"),
            ("B", "IO", "Progress", "Death"),
        ]
    )
    kept_pairs = without_unestimable_actions(pairs)
    assert set(zip(kept_pairs["category"], kept_pairs["action"])) == {
        ("A", "Chemo"),
        ("B", "IO"),
    }
    assert len(kept_pairs) == 4


def test_the_three_levels_split_leaves_an_unestimable_action_unfitted():
    cells = count_table(
        estimable_treated_pairs(
            "targ_pdl1_three_levels_age65", _pairs(PAIRS_WITH_AN_UNESTIMABLE_ACTION)
        )
    )
    assert set(cells["action_class"]) == {"Chemo"}


@pytest.mark.parametrize("stratification", ["targ_pdl1", "pdl1_high", "pdl1_pos"])
def test_the_other_stratifications_raise_on_an_unestimable_action(stratification):
    with pytest.raises(ValueError, match="can't be estimated"):
        count_table(
            estimable_treated_pairs(
                stratification, _pairs(PAIRS_WITH_AN_UNESTIMABLE_ACTION)
            )
        )
