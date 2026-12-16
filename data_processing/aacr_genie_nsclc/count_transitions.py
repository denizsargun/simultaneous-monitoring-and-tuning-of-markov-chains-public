# Copyright (c) 2025-2026 Deniz Sargun
# SPDX-License-Identifier: AGPL-3.0-only

"""
Observed transition counts of the Stage IV single-cancer NSCLC cohort.

For one stratification (see STRATIFICATIONS):

1. Cohort: patients with a single cancer whose index cancer is Stage IV, each
   assigned to one category of the stratification. With a cohort exclusion
   (cohort_exclusions), its patients are left out before anything is counted.
2. States: imaging results and medical oncologist assessments become Progress
   or Disease Control (PD -> Progress; SD, PR, MIXED -> Disease Control; one
   state per patient-day, PD > PR > SD > MIXED); a death is a Death event.
3. Actions: each regimen gets an NCCN-aligned category (regimen_categories)
   and, through ACTION_BY_REGIMEN_CATEGORY, one of the five modelled actions.
4. Pairs: consecutive events of a patient. Pairs of events inside treatment
   windows carry the action active at the first event; pairs of events outside
   every window are untreated (action "None").
5. Count tables, one row per (category, action, from state, to state) cell.
   A stratification that leaves unestimable actions unfitted first drops the
   treated pairs of each (category, action) without observed transitions from
   some live state (without_unestimable_actions); any other one raises.
   T_nsclc_3state_<matrix set>.parquet (treated) and
   P0_nsclc_3state_<matrix set>.parquet (untreated), in the work directory.
   The matrix set is the stratification, or
   <stratification>_wo_<exclusion name> with a cohort exclusion. Columns:
   category, action_class, from_state, to_state, prob (row-normalized
   observed frequency), count, total (transitions from from_state),
   delta_days_mean (mean days between the cell's two events), n_transitions
   (pairs of the category and action), stratification_mode. Death is
   absorbing.

Per Tenet 3 there are no fallbacks: a missing input, an unknown label or a
state without observed transitions raises. The one exception is the named rule
of step 5: a stratification with leave_unestimable_actions_unfitted drops, and
logs, the treated pairs of a (category, action) without observed transitions
from some live state; untreated pairs always raise.
"""

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_processing.aacr_genie_nsclc.cohort_exclusions import (
    CohortExclusion,
    name_of_matrix_set,
)
from data_processing.aacr_genie_nsclc.load_raw_tables import (
    clean_text_columns,
    require_columns,
)
from data_processing.aacr_genie_nsclc.pdl1_categories import UNKNOWN_PDL1_CATEGORY
from data_processing.aacr_genie_nsclc.regimen_categories import (
    REGIMEN_CATEGORIES,
    nccn_regimen_category,
)

logger = logging.getLogger(__name__)

# ======================================================================
# States and actions
# ======================================================================

STATES = ["Progress", "Disease Control", "Death"]
DEATH_STATE = "Death"
UNTREATED_ACTION = "None"
ACTIONS = ["Chemo", "IO", "Targeted", "Chemo+VEGF", "Investigational"]

# Assessment label of an imaging result or oncologist assessment, and of a death
STATE_BY_ASSESSMENT = {
    "PD": "Progress",
    "SD": "Disease Control",
    "PR": "Disease Control",
    "MIXED": "Disease Control",
    "D": "Death",
}
NO_ASSESSMENT = "MISS"
# os_dx_status values of a patient who died
DEAD_VITAL_STATUSES = ["DEAD", "1"]
DEATH_ASSESSMENT = "D"
# image_overall values (exact match, case-insensitive) per assessment label
IMAGING_RESULTS_BY_ASSESSMENT = {
    "PR": ["IMPROVING/RESPONDING"],
    "SD": ["STABLE/NO CHANGE"],
    "PD": ["PROGRESSING/WORSENING/ENLARGING"],
    "MIXED": ["MIXED"],
}
# md_ca_status patterns (substring, case-insensitive) per assessment label;
# a later label overrides an earlier one
ONCOLOGIST_STATUS_PATTERNS_BY_ASSESSMENT = {
    "PR": ["IMPROVING/RESPONDING"],
    "SD": ["STABLE/NO CHANGE"],
    "PD": ["PROGRESSING/WORSENING/ENLARGING"],
    "MIXED": ["MIXED"],
}
# Which assessment counts when a patient has several on one day (higher wins)
SAME_DAY_ASSESSMENT_PRECEDENCE = {"PD": 4, "PR": 3, "SD": 2, "MIXED": 1, "MISS": 0}

# Modelled action of each regimen category; the excluded categories' regimens
# are dropped
ACTION_BY_REGIMEN_CATEGORY = {
    "Platinum doublet": "Chemo",
    "Single-agent chemo": "Chemo",
    # IO includes IO + Chemo, which is too sparse on its own
    "IO mono": "IO",
    "IO + Chemo": "IO",
    "IO + Chemo (Sq)": "IO",
    "IO + IO (Nivo/Ipi)": "IO",
    # Targeted: every kinase-inhibitor class
    "EGFR TKI": "Targeted",
    "ALK/ROS1 TKI": "Targeted",
    "BRAF/MEK": "Targeted",
    "KRAS G12C": "Targeted",
    "MET TKI": "Targeted",
    "RET TKI": "Targeted",
    "NTRK TKI": "Targeted",
    "HER2 targeted": "Targeted",
    "Other TKI": "Targeted",
    "Chemo + VEGF": "Chemo+VEGF",
    "Chemo + VEGF (maint)": "Chemo+VEGF",
    "IO + Chemo + VEGF": "Chemo+VEGF",
    "Docetaxel + Ramucirumab": "Chemo+VEGF",
    "Investigational": "Investigational",
}
EXCLUDED_REGIMEN_CATEGORIES = {"VEGF mono", "Non-NSCLC", "Other"}
_unassigned_regimen_categories = REGIMEN_CATEGORIES - (
    set(ACTION_BY_REGIMEN_CATEGORY) | EXCLUDED_REGIMEN_CATEGORIES
)
if _unassigned_regimen_categories:
    raise ValueError(
        "Regimen categories neither mapped to an action nor excluded: "
        f"{sorted(_unassigned_regimen_categories)}"
    )
if set(ACTION_BY_REGIMEN_CATEGORY.values()) != set(ACTIONS):
    raise ValueError("ACTION_BY_REGIMEN_CATEGORY must map onto exactly ACTIONS")

# ======================================================================
# Stratifications
# ======================================================================

# A patient has a targetable driver if any of their regimens names one of these
# drugs (a treatment proxy: untested patients, and patients who died before
# targeted therapy, count as without one). IO and anti-VEGF drugs imply no
# specific driver and are not listed. Generic names plus common brand names.
TARGETABLE_DRIVER_DRUG_TERMS = [
    # EGFR inhibitors
    r"osimertinib",
    r"tagrisso",
    r"azd9291",
    r"amivantamab",
    r"rybrevant",
    r"lazertinib",
    r"lazcluze",
    r"datopotamab",  # Datopotamab Deruxtecan (Dato-DXd)
    r"afatinib",
    r"gilotrif",
    r"erlotinib",
    r"tarceva",
    r"gefitinib",
    r"iressa",
    # ALK inhibitors
    r"alectinib",
    r"alecensa",
    r"brigatinib",
    r"alunbrig",
    r"lorlatinib",
    r"lorbrena",
    r"crizotinib",
    r"xalkori",
    r"ceritinib",
    r"zykadia",
    r"entrectinib",
    r"rozlytrek",
    r"repotrectinib",
    r"augtyro",
    r"taletrectinib",
    # RET inhibitors
    r"selpercatinib",
    r"retevmo",
    r"pralsetinib",
    r"gavreto",
    # MET inhibitors
    r"capmatinib",
    r"tabrecta",
    r"tepotinib",
    r"tepmetko",
    r"telisotuzumab",  # Telisotuzumab Vedotin (Teliso-V)
    # KRAS G12C inhibitors
    r"sotorasib",
    r"lumakras",
    r"adagrasib",
    r"krazati",
    # BRAF / MEK inhibitors
    r"dabrafenib",
    r"tafinlar",
    r"trametinib",
    r"mekinist",
    r"encorafenib",
    r"braftovi",
    r"binimetinib",
    r"mektovi",
    # HER2 inhibitors
    r"trastuzumab.*deruxtecan",
    r"enhertu",
    r"t-dxd",
    r"fam-trastuzumab",
    r"zongertinib",
]
TARGETABLE_DRIVER_DRUG_PATTERN = re.compile(
    "(?:" + "|".join(TARGETABLE_DRIVER_DRUG_TERMS) + ")", flags=re.IGNORECASE
)
# Regimen columns searched for those drugs
REGIMEN_DRUG_COLUMN_NAMES = [
    "regimen_drugs",
    "drugs_drug_1",
    "drugs_drug_2",
    "drugs_drug_3",
    "drugs_drug_4",
    "drugs_drug_5",
]
# targ_pdl1: PD-L1 side of a patient without a targetable driver
PDL1_SIDE_BY_PDL1_CATEGORY = {
    "≥50%": "High",
    "1-49%": "Low",
    "<1%": "Low",
    UNKNOWN_PDL1_CATEGORY: "Unknown",
}

# targ_pdl1_three_levels_age65: PD-L1 level of a patient without a targetable
# driver
PDL1_LEVEL_BY_PDL1_CATEGORY = {
    "<1%": "0",
    "1-49%": "1-49",
    "≥50%": "50+",
    UNKNOWN_PDL1_CATEGORY: "Unknown",
}
# targ_pdl1_three_levels_age65: age group by age at diagnosis of the index
# cancer, in years (days from birth / 365.25), below or at least the threshold
AGE_AT_DIAGNOSIS_COLUMN_NAME = "dob_ca_dx_yrs"
AGE_GROUP_THRESHOLD_YEARS = 65
YOUNGER_AGE_GROUP = f"<{AGE_GROUP_THRESHOLD_YEARS}"
OLDER_AGE_GROUP = f">={AGE_GROUP_THRESHOLD_YEARS}"

# leave_unestimable_actions_unfitted: whether a (category, action) without
# observed transitions from some live state is left unfitted (its pairs are
# dropped and logged by without_unestimable_actions) instead of raising
STRATIFICATIONS: Dict[str, Dict] = {
    # Tested patients only: PD-L1 'unknown' patients are left out
    "pdl1_high": {
        "description": "PD-L1 High (>=50%) vs Low/Neg (<50%) — IO-mono FDA cutoff",
        "categories": ["High", "Low"],
        "category_by_pdl1_category": {"≥50%": "High", "1-49%": "Low", "<1%": "Low"},
        "leave_unestimable_actions_unfitted": False,
    },
    "pdl1_pos": {
        "description": "PD-L1 Positive (>=1%) vs Negative (<1%) — IO-eligible cutoff",
        "categories": ["Positive", "Negative"],
        "category_by_pdl1_category": {
            "≥50%": "Positive",
            "1-49%": "Positive",
            "<1%": "Negative",
        },
        "leave_unestimable_actions_unfitted": False,
    },
    # Every patient: Targetable+ if they have a targetable driver, else
    # T-/PDL1-<side> by PDL1_SIDE_BY_PDL1_CATEGORY
    "targ_pdl1": {
        "description": (
            "Targetable driver (drug proxy) then PD-L1 for driver-"
            "negative: Targetable+ / T-.High(>=50%) / T-.Low(<50%) / "
            "T-.Unknown"
        ),
        "categories": [
            "Targetable+",
            "T-/PDL1-High",
            "T-/PDL1-Low",
            "T-/PDL1-Unknown",
        ],
        "leave_unestimable_actions_unfitted": False,
    },
    # Every patient: Targetable+ if they have a targetable driver, else
    # T-/PDL1-<level> by PDL1_LEVEL_BY_PDL1_CATEGORY; each group split into
    # YOUNGER_AGE_GROUP and OLDER_AGE_GROUP, as '<group> | <age group>'
    "targ_pdl1_three_levels_age65": {
        "description": (
            "Targetable driver (drug proxy), then PD-L1 0 (<1%) / 1-49 / 50+ / "
            "Unknown for driver-negative patients, each split at age "
            f"{AGE_GROUP_THRESHOLD_YEARS} at diagnosis"
        ),
        "categories": [
            f"{group} | {age_group}"
            for group in ["Targetable+"]
            + [f"T-/PDL1-{level}" for level in PDL1_LEVEL_BY_PDL1_CATEGORY.values()]
            for age_group in [YOUNGER_AGE_GROUP, OLDER_AGE_GROUP]
        ],
        "leave_unestimable_actions_unfitted": True,
    },
}


def is_stage_four(stage_at_diagnosis) -> bool:
    """True if stage_dx is Stage IV (IV, IVA, IVB, ...)."""
    if pd.isna(stage_at_diagnosis):
        return False
    return bool(re.search(r"\bIV\b", str(stage_at_diagnosis).upper().strip()))


# ======================================================================
# Pairs and count tables (generic in states and actions)
# ======================================================================


def consecutive_event_pairs(events: pd.DataFrame) -> pd.DataFrame:
    """Each record's consecutive events as (from_state, to_state) pairs.

    events has record_id, t_days, state and action columns; a pair carries the
    action and the day of its first event and the days between its two events.
    """
    events = events.sort_values(["record_id", "t_days"])
    pair_rows: List[Dict] = []
    for record_id, record_events in events.groupby("record_id", sort=False):
        record_events = record_events.sort_values("t_days")
        states = record_events["state"].values
        days = record_events["t_days"].values
        actions = record_events["action"].values
        for event_index in range(len(states) - 1):
            pair_rows.append(
                {
                    "record_id": record_id,
                    "from_state": states[event_index],
                    "to_state": states[event_index + 1],
                    "action": actions[event_index],
                    "from_day": days[event_index],
                    "delta_days": days[event_index + 1] - days[event_index],
                }
            )
    return pd.DataFrame(pair_rows)


def without_unestimable_actions(pairs: pd.DataFrame) -> pd.DataFrame:
    """pairs without those of each (category, action) that never leaves a live state.

    A row of T can't be estimated from a live state without observed
    transitions, so such an action is left unfitted for the category: its pairs
    are dropped, fit_additive_tuning_matrices writes no entry for it, and the
    runner treats it as not fitted. Each one is logged with its number of pairs.
    """
    live_states = [state for state in STATES if state != DEATH_STATE]
    is_kept = pd.Series(True, index=pairs.index)
    for (category, action), category_action_pairs in pairs.groupby(
        ["category", "action"]
    ):
        unobserved_states = [
            state
            for state in live_states
            if not (category_action_pairs["from_state"] == state).any()
        ]
        if unobserved_states:
            is_kept.loc[category_action_pairs.index] = False
            logger.info(
                f"({category}, {action}) left unfitted: no observed transitions "
                f"from {unobserved_states}; {len(category_action_pairs)} pairs "
                "dropped"
            )
    return pairs[is_kept]


def estimable_treated_pairs(
    stratification: str, treated_pairs: pd.DataFrame
) -> pd.DataFrame:
    """The treated pairs count_table receives for the stratification.

    Without the pairs of unestimable actions (without_unestimable_actions) if
    the stratification leaves them unfitted, else all of them, so that
    count_table raises on such an action.
    """
    if STRATIFICATIONS[stratification]["leave_unestimable_actions_unfitted"]:
        return without_unestimable_actions(treated_pairs)
    return treated_pairs


def age_groups(index_cancers: pd.DataFrame) -> pd.Series:
    """YOUNGER_AGE_GROUP or OLDER_AGE_GROUP per index cancer; raises on a missing age."""
    require_columns(
        index_cancers, [AGE_AT_DIAGNOSIS_COLUMN_NAME], "cancer_level_dataset_index.csv"
    )
    ages_years = pd.to_numeric(
        index_cancers[AGE_AT_DIAGNOSIS_COLUMN_NAME], errors="raise"
    )
    if ages_years.isna().any():
        raise ValueError(
            f"{int(ages_years.isna().sum())} patients have no "
            f"{AGE_AT_DIAGNOSIS_COLUMN_NAME}, hence no age group"
        )
    return ages_years.ge(AGE_GROUP_THRESHOLD_YEARS).map(
        {False: YOUNGER_AGE_GROUP, True: OLDER_AGE_GROUP}
    )


def count_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per (category, action, from state, to state) cell of the pairs.

    Raises if a pair leaves Death (Death is absorbing) or if a live state of a
    (category, action) has no observed transitions.
    """
    cell_rows: List[Dict] = []
    for (category, action), category_action_pairs in pairs.groupby(
        ["category", "action"]
    ):
        number_of_pairs = len(category_action_pairs)
        transition_matrix = pd.DataFrame(0, index=STATES, columns=STATES, dtype=float)
        for from_state in STATES:
            pairs_from_state = category_action_pairs[
                category_action_pairs["from_state"] == from_state
            ]
            number_from_state = len(pairs_from_state)
            if from_state == DEATH_STATE:
                if number_from_state:
                    raise ValueError(
                        f"({category}, {action}): {number_from_state} observed "
                        "transitions leave Death, which is absorbing"
                    )
                transition_matrix.loc[DEATH_STATE, :] = [
                    1.0 if to_state == DEATH_STATE else 0.0 for to_state in STATES
                ]
            else:
                if number_from_state == 0:
                    raise ValueError(
                        f"({category}, {action}): no observed transitions from "
                        f"{from_state!r}, so its row can't be estimated"
                    )
                to_state_counts = pairs_from_state["to_state"].value_counts()
                for to_state in STATES:
                    transition_matrix.loc[from_state, to_state] = (
                        to_state_counts.get(to_state, 0) / number_from_state
                    )
                transition_matrix.loc[from_state] /= transition_matrix.loc[
                    from_state
                ].sum()

            for to_state in STATES:
                cell_pairs = pairs_from_state[pairs_from_state["to_state"] == to_state]
                cell_rows.append(
                    {
                        "category": category,
                        "action_class": action,
                        "from_state": from_state,
                        "to_state": to_state,
                        "prob": transition_matrix.loc[from_state, to_state],
                        "count": len(cell_pairs),
                        "total": number_from_state,
                        "delta_days_mean": cell_pairs["delta_days"].mean(),
                        "n_transitions": number_of_pairs,
                    }
                )
    return pd.DataFrame(cell_rows)


# ======================================================================
# The cohort's count tables
# ======================================================================


class TransitionCounter:
    """Writes the treated and untreated count tables of one stratification.

    cohort_exclusion: patients left out of the cohort, or None for every
    patient of the stratification.
    """

    def __init__(
        self,
        raw_data_directory: Path,
        work_directory: Path,
        stratification: str,
        cohort_exclusion: Optional[CohortExclusion],
    ):
        if stratification not in STRATIFICATIONS:
            raise ValueError(
                f"Unknown stratification {stratification!r}; expected one of "
                f"{list(STRATIFICATIONS)}"
            )
        self.raw_data_directory = raw_data_directory
        self.work_directory = work_directory
        self.stratification = stratification
        self.cohort_exclusion = cohort_exclusion
        self.matrix_set_name = name_of_matrix_set(stratification, cohort_exclusion)
        logger.info(
            f"Stratification: {stratification} "
            f"({STRATIFICATIONS[stratification]['description']}); matrix set "
            f"{self.matrix_set_name}"
        )

    # ------------------------------------------------------------------
    # 1. Cohort
    # ------------------------------------------------------------------

    def cohort(self) -> pd.DataFrame:
        """Index cancers of the single-cancer Stage IV patients, with a category.

        Every patient of the stratification; counted_cohort leaves out the cohort
        exclusion's. Raises if the exclusion lists a patient who is not a
        single-cancer Stage IV patient.
        """
        patients = pd.read_parquet(self.work_directory / "patient_level_nsclc.parquet")
        index_cancers = clean_text_columns(
            pd.read_csv(
                self.raw_data_directory / "cancer_level_dataset_index.csv",
                low_memory=False,
            )
        )
        require_columns(
            index_cancers,
            ["record_id", "stage_dx", "os_dx_status", "tt_os_dx_days"],
            "cancer_level_dataset_index.csv",
        )

        single_cancer_record_ids = set(
            patients.loc[patients["n_cancers"] == 1, "record_id"]
        )
        index_cancers = index_cancers[
            index_cancers["record_id"].isin(single_cancer_record_ids)
        ].copy()
        number_single_cancer = len(index_cancers)
        index_cancers = index_cancers[
            index_cancers["stage_dx"].apply(is_stage_four)
        ].copy()
        logger.info(
            f"Stage IV: {len(index_cancers):,} of {number_single_cancer:,} "
            "single-cancer patients"
        )
        if self.cohort_exclusion is not None:
            self._require_stage_four_patients(set(index_cancers["record_id"]))

        index_cancers["pdl1_category"] = self._pdl1_categories(
            index_cancers["record_id"]
        )
        if self.stratification == "targ_pdl1":
            index_cancers["category"] = self._targeted_pdl1_categories(index_cancers)
        elif self.stratification == "targ_pdl1_three_levels_age65":
            index_cancers["category"] = self._targeted_pdl1_level_age_categories(
                index_cancers
            )
        else:
            index_cancers = self._tested_pdl1_cohort(index_cancers)
        logger.info(f"Categories: {index_cancers['category'].value_counts().to_dict()}")
        return index_cancers

    def _require_stage_four_patients(self, stage_four_record_ids: set) -> None:
        """Raise if the cohort exclusion lists a patient outside stage_four_record_ids."""
        unknown_record_ids = self.cohort_exclusion.record_ids - stage_four_record_ids
        if unknown_record_ids:
            raise ValueError(
                f"Cohort exclusion {self.cohort_exclusion.name!r} lists "
                f"{len(unknown_record_ids)} patients who are not single-cancer "
                "Stage IV patients; check its record ID file"
            )

    def counted_cohort(self) -> pd.DataFrame:
        """The cohort without the cohort exclusion's patients.

        Logs how many of them were in the cohort, by category. A listed patient
        who is not in the stratification's cohort (one without a PD-L1 result,
        in pdl1_high and pdl1_pos) is not counted.
        """
        cohort = self.cohort()
        if self.cohort_exclusion is None:
            return cohort
        is_excluded = cohort["record_id"].isin(self.cohort_exclusion.record_ids)
        logger.info(
            f"Cohort exclusion {self.cohort_exclusion.name!r}: "
            f"{int(is_excluded.sum())} of its {len(self.cohort_exclusion.record_ids)} "
            f"patients are in the {self.stratification} cohort and are left out "
            f"({cohort.loc[is_excluded, 'category'].value_counts().to_dict()})"
        )
        return cohort[~is_excluded].copy()

    def _pdl1_categories(self, record_ids: pd.Series) -> pd.Series:
        """Each patient's PD-L1 category; raises if a patient has none."""
        pdl1_categories = pd.read_parquet(
            self.work_directory / "pdl1_features_nsclc.parquet"
        )
        if pdl1_categories["record_id"].duplicated().any():
            raise ValueError("pdl1_features_nsclc.parquet has duplicate patients")
        pdl1_category_by_record_id = pdl1_categories.set_index("record_id")[
            "pdl1_category"
        ]
        without_pdl1 = ~record_ids.isin(pdl1_category_by_record_id.index)
        if without_pdl1.any():
            raise ValueError(
                f"{int(without_pdl1.sum())} cohort patients have no pathology "
                "report, hence no PD-L1 category; decide how to classify them"
            )
        return record_ids.map(pdl1_category_by_record_id)

    def _targeted_pdl1_categories(self, index_cancers: pd.DataFrame) -> pd.Series:
        """targ_pdl1: Targetable+, or T-/PDL1-<side> for a patient without a driver."""
        unknown_pdl1_categories = set(index_cancers["pdl1_category"]) - set(
            PDL1_SIDE_BY_PDL1_CATEGORY
        )
        if unknown_pdl1_categories:
            raise ValueError(
                f"PD-L1 categories without a targ_pdl1 side: "
                f"{sorted(unknown_pdl1_categories)}"
            )
        has_targetable_driver = self._has_targetable_driver(index_cancers["record_id"])
        logger.info(
            f"Targetable driver (drug proxy): {int(has_targetable_driver.sum()):,} "
            f"of {len(index_cancers):,} patients"
        )
        without_driver_category = "T-/PDL1-" + index_cancers["pdl1_category"].map(
            PDL1_SIDE_BY_PDL1_CATEGORY
        )
        return without_driver_category.where(~has_targetable_driver, "Targetable+")

    def _targeted_pdl1_level_age_categories(
        self, index_cancers: pd.DataFrame
    ) -> pd.Series:
        """targ_pdl1_three_levels_age65: '<group> | <age group>' per patient."""
        unknown_pdl1_categories = set(index_cancers["pdl1_category"]) - set(
            PDL1_LEVEL_BY_PDL1_CATEGORY
        )
        if unknown_pdl1_categories:
            raise ValueError(
                f"PD-L1 categories without a {self.stratification} level: "
                f"{sorted(unknown_pdl1_categories)}"
            )
        has_targetable_driver = self._has_targetable_driver(index_cancers["record_id"])
        logger.info(
            f"Targetable driver (drug proxy): {int(has_targetable_driver.sum()):,} "
            f"of {len(index_cancers):,} patients"
        )
        group = (
            "T-/PDL1-" + index_cancers["pdl1_category"].map(PDL1_LEVEL_BY_PDL1_CATEGORY)
        ).where(~has_targetable_driver, "Targetable+")
        return group + " | " + age_groups(index_cancers)

    def _tested_pdl1_cohort(self, index_cancers: pd.DataFrame) -> pd.DataFrame:
        """pdl1_high / pdl1_pos: tested patients only, with their category."""
        category_by_pdl1_category = STRATIFICATIONS[self.stratification][
            "category_by_pdl1_category"
        ]
        is_tested = index_cancers["pdl1_category"] != UNKNOWN_PDL1_CATEGORY
        unknown_pdl1_categories = set(
            index_cancers.loc[is_tested, "pdl1_category"]
        ) - set(category_by_pdl1_category)
        if unknown_pdl1_categories:
            raise ValueError(
                f"PD-L1 categories without a {self.stratification} category: "
                f"{sorted(unknown_pdl1_categories)}"
            )
        tested_index_cancers = index_cancers[is_tested].copy()
        logger.info(
            f"PD-L1 tested: {len(tested_index_cancers):,} of {len(index_cancers):,}"
        )
        tested_index_cancers["category"] = tested_index_cancers["pdl1_category"].map(
            category_by_pdl1_category
        )
        return tested_index_cancers

    def _has_targetable_driver(self, record_ids: pd.Series) -> pd.Series:
        """True for patients with a regimen naming a targetable-driver drug.

        A patient without any regimen has no targeted-drug exposure, so False.
        """
        regimens = pd.read_parquet(self.work_directory / "regimen_level_nsclc.parquet")
        require_columns(
            regimens, REGIMEN_DRUG_COLUMN_NAMES, "regimen_level_nsclc.parquet"
        )
        drug_text = (
            regimens[REGIMEN_DRUG_COLUMN_NAMES].astype(str).agg(" ".join, axis=1)
        )
        exposed_record_ids = set(
            regimens.loc[
                drug_text.str.contains(TARGETABLE_DRIVER_DRUG_PATTERN), "record_id"
            ]
        )
        return record_ids.isin(exposed_record_ids)

    # ------------------------------------------------------------------
    # 2. Events
    # ------------------------------------------------------------------

    def assessment_events(self, cohort_record_ids: set) -> pd.DataFrame:
        """Imaging results and oncologist assessments as dated states."""
        imaging = pd.read_parquet(self.work_directory / "imaging_level_nsclc.parquet")
        oncologist_assessments = pd.read_parquet(
            self.work_directory / "moa_level_nsclc.parquet"
        )
        require_columns(
            imaging, ["record_id", "t_days", "image_overall"], "imaging table"
        )
        require_columns(
            oncologist_assessments,
            ["record_id", "t_days", "md_ca_status"],
            "oncologist assessment table",
        )
        imaging = imaging[imaging["record_id"].isin(cohort_record_ids)].copy()
        oncologist_assessments = oncologist_assessments[
            oncologist_assessments["record_id"].isin(cohort_record_ids)
        ].copy()

        imaging["assessment"] = NO_ASSESSMENT
        imaging_results = imaging["image_overall"].astype(str).str.upper().str.strip()
        for assessment, results in IMAGING_RESULTS_BY_ASSESSMENT.items():
            matches = imaging_results.isin([result.upper() for result in results])
            imaging.loc[matches, "assessment"] = assessment

        oncologist_assessments["assessment"] = NO_ASSESSMENT
        oncologist_statuses = oncologist_assessments["md_ca_status"].astype(str)
        for assessment, patterns in ONCOLOGIST_STATUS_PATTERNS_BY_ASSESSMENT.items():
            for pattern in patterns:
                matches = oncologist_statuses.str.contains(pattern, case=False)
                oncologist_assessments.loc[matches, "assessment"] = assessment

        event_column_names = ["record_id", "t_days", "assessment"]
        events = pd.concat(
            [
                imaging[event_column_names],
                oncologist_assessments[event_column_names],
            ],
            ignore_index=True,
        )
        number_of_events = len(events)
        events = events.dropna(subset=["t_days"])
        logger.info(
            f"Assessments: {len(events):,} dated of {number_of_events:,}; undated "
            "ones are dropped"
        )

        events["precedence"] = events["assessment"].map(SAME_DAY_ASSESSMENT_PRECEDENCE)
        events = events.sort_values(
            ["record_id", "t_days", "precedence"], ascending=[True, True, False]
        )
        events = events.drop_duplicates(subset=["record_id", "t_days"], keep="first")
        events = events.drop(columns=["precedence"])
        events = events[events["assessment"] != NO_ASSESSMENT].copy()
        events["state"] = events["assessment"].map(STATE_BY_ASSESSMENT)
        logger.info(
            f"Assessment events: {len(events):,} "
            f"({events['state'].value_counts().to_dict()})"
        )
        return events

    @staticmethod
    def death_events(index_cancers: pd.DataFrame) -> pd.DataFrame:
        """Each dead patient's death, dated in days from diagnosis."""
        vital_status = index_cancers["os_dx_status"].astype(str).str.upper().str.strip()
        days_to_death = pd.to_numeric(index_cancers["tt_os_dx_days"], errors="raise")
        dead = index_cancers[
            vital_status.isin(DEAD_VITAL_STATUSES) & days_to_death.notna()
        ]
        deaths = pd.DataFrame(
            {
                "record_id": dead["record_id"],
                "t_days": days_to_death[dead.index],
                "assessment": DEATH_ASSESSMENT,
                "state": DEATH_STATE,
            }
        )
        deaths = deaths.sort_values("t_days").drop_duplicates(
            subset=["record_id"], keep="first"
        )
        logger.info(f"Death events: {len(deaths):,}")
        return deaths

    # ------------------------------------------------------------------
    # 3. Treatment windows
    # ------------------------------------------------------------------

    def treatment_windows(self, cohort_record_ids: set) -> pd.DataFrame:
        """Each modelled regimen as (record_id, start_day, end_day, action)."""
        regimens = pd.read_csv(
            self.raw_data_directory / "regimen_cancer_level_dataset.csv",
            low_memory=False,
        )
        require_columns(
            regimens,
            [
                "record_id",
                "regimen_drugs",
                "dx_reg_start_int",
                "dx_reg_end_all_int",
                "dx_reg_end_any_int",
            ],
            "regimen_cancer_level_dataset.csv",
        )
        regimens = regimens[regimens["record_id"].isin(cohort_record_ids)].copy()
        for column_name in [
            "dx_reg_start_int",
            "dx_reg_end_all_int",
            "dx_reg_end_any_int",
        ]:
            regimens[column_name] = pd.to_numeric(regimens[column_name], errors="raise")

        regimens["start_day"] = regimens["dx_reg_start_int"]
        # A regimen ends when all its drugs end, or else when any drug ends
        regimens["end_day"] = regimens["dx_reg_end_all_int"].fillna(
            regimens["dx_reg_end_any_int"]
        )
        regimens["regimen_category"] = regimens["regimen_drugs"].apply(
            nccn_regimen_category
        )
        regimens["action"] = regimens["regimen_category"].map(
            ACTION_BY_REGIMEN_CATEGORY
        )

        is_modelled = regimens["regimen_category"].isin(ACTION_BY_REGIMEN_CATEGORY)
        is_dated = regimens["start_day"].notna()
        logger.info(
            f"Regimens: {int((is_modelled & is_dated).sum()):,} kept of "
            f"{len(regimens):,} ({int((~is_modelled).sum())} in excluded "
            f"categories, {int((is_modelled & ~is_dated).sum())} without a start)"
        )
        windows = regimens[is_modelled & is_dated]
        logger.info(f"Actions: {windows['action'].value_counts().to_dict()}")
        return windows[["record_id", "start_day", "end_day", "action"]].copy()

    # ------------------------------------------------------------------
    # 4. Treated and untreated events
    # ------------------------------------------------------------------

    @staticmethod
    def _windows_containing_events(
        events: pd.DataFrame, windows: pd.DataFrame, how: str
    ) -> pd.DataFrame:
        """events merged with windows (how='inner' or 'left'), with a containment flag.

        An open window (no end day) contains every event from its start on.
        """
        merged = events.merge(windows, on="record_id", how=how)
        merged["in_window"] = (
            merged["start_day"].notna()
            & (merged["t_days"] >= merged["start_day"])
            & (merged["t_days"].le(merged["end_day"]) | merged["end_day"].isna())
        )
        return merged

    def treated_events(
        self, events: pd.DataFrame, windows: pd.DataFrame
    ) -> pd.DataFrame:
        """Events inside a treatment window, each with that window's action.

        When windows overlap, the earliest-starting one is kept. Known issue: a
        window without an end day contains every later event, so an open window
        takes the events of regimens that start after it. Known issue: a death
        outside every window is credited to the patient's last regimen, however
        long after it ended.
        """
        merged = self._windows_containing_events(events, windows, how="inner")
        treated = merged[merged["in_window"]].drop(columns=["in_window"])
        treated = treated.sort_values("start_day")
        treated = treated.drop_duplicates(subset=["record_id", "t_days"], keep="first")
        logger.info(
            f"Events in a treatment window: {len(treated):,} of {len(events):,}"
        )

        deaths = events[events["state"] == DEATH_STATE]
        if deaths.empty:
            return treated
        treated_death_keys = set(
            zip(
                treated.loc[treated["state"] == DEATH_STATE, "record_id"],
                treated.loc[treated["state"] == DEATH_STATE, "t_days"],
            )
        )
        is_treated_death = deaths.apply(
            lambda death: (death["record_id"], death["t_days"]) in treated_death_keys,
            axis=1,
        )
        deaths_outside_windows = deaths[~is_treated_death]
        if len(deaths_outside_windows) > 0:
            last_windows = windows.sort_values("start_day").drop_duplicates(
                subset=["record_id"], keep="last"
            )
            credited_deaths = deaths_outside_windows.merge(
                last_windows, on="record_id", how="inner"
            )
            treated = pd.concat([treated, credited_deaths], ignore_index=True)
            logger.info(
                f"Deaths credited to the last regimen: {len(credited_deaths):,}"
            )
        return treated

    def untreated_events(
        self, events: pd.DataFrame, windows: pd.DataFrame
    ) -> pd.DataFrame:
        """Events outside every treatment window.

        Known issue, not yet checked: a death outside every window is also
        credited to a regimen by treated_events, so it may count twice.
        """
        merged = self._windows_containing_events(events, windows, how="left")
        treated_keys = merged.loc[
            merged["in_window"], ["record_id", "t_days"]
        ].drop_duplicates()
        labelled = events.merge(
            treated_keys.assign(is_treated=True), on=["record_id", "t_days"], how="left"
        )
        return labelled[labelled["is_treated"].isna()].drop(columns=["is_treated"])

    # ------------------------------------------------------------------
    # 5. Count tables
    # ------------------------------------------------------------------

    def transition_pairs(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """(treated pairs, untreated pairs) of the counted cohort, with category.

        A treated pair also carries regimen_start_day, the start of the
        treatment window of its first event. The treated pairs are all of them:
        the stratification's rule on unestimable actions is not applied here
        (see estimable_treated_pairs).
        """
        cohort = self.counted_cohort()
        cohort_record_ids = set(cohort["record_id"])
        category_by_record_id = cohort.set_index("record_id")["category"]

        events = pd.concat(
            [self.assessment_events(cohort_record_ids), self.death_events(cohort)],
            ignore_index=True,
        )
        events = events.sort_values(["record_id", "t_days"])
        windows = self.treatment_windows(cohort_record_ids)

        treated_events = self.treated_events(events, windows)
        if treated_events.duplicated(subset=["record_id", "t_days"]).any():
            raise ValueError("Two treated events of a patient fall on the same day")
        treated_pairs = consecutive_event_pairs(treated_events)
        treated_pairs["category"] = treated_pairs["record_id"].map(
            category_by_record_id
        )
        regimen_start_day_by_event = treated_events.set_index(["record_id", "t_days"])[
            "start_day"
        ]
        treated_pairs["regimen_start_day"] = regimen_start_day_by_event.reindex(
            pd.MultiIndex.from_arrays(
                [treated_pairs["record_id"], treated_pairs["from_day"]]
            )
        ).to_numpy()
        untreated = self.untreated_events(events, windows).assign(
            action=UNTREATED_ACTION
        )
        untreated_pairs = consecutive_event_pairs(untreated)
        untreated_pairs["category"] = untreated_pairs["record_id"].map(
            category_by_record_id
        )
        logger.info(
            f"Pairs: {len(treated_pairs):,} treated "
            f"({treated_pairs['action'].value_counts().to_dict()}), "
            f"{len(untreated_pairs):,} untreated"
        )
        return treated_pairs, untreated_pairs

    def write_count_tables(self) -> None:
        """Write T_nsclc_3state_<matrix set>.parquet and P0_nsclc_3state_<matrix set>.parquet."""
        treated_pairs, untreated_pairs = self.transition_pairs()
        treated_pairs = estimable_treated_pairs(self.stratification, treated_pairs)
        for pairs, file_prefix in (
            (treated_pairs, "T_nsclc_3state"),
            (untreated_pairs, "P0_nsclc_3state"),
        ):
            if pairs.empty:
                raise ValueError(f"No {file_prefix} transition pairs")
            cells = count_table(pairs)
            cells["stratification_mode"] = self.stratification
            cells_path = (
                self.work_directory / f"{file_prefix}_{self.matrix_set_name}.parquet"
            )
            cells.to_parquet(cells_path, index=False)
            logger.info(f"Saved {len(cells)} cells to {cells_path}")
