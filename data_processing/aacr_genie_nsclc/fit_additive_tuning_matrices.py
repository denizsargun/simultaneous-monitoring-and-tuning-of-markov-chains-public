# Copyright (c) 2025-2026 Deniz Sargun
# SPDX-License-Identifier: AGPL-3.0-only

"""
Weekly baseline P_0 and additive tuning matrices T, in the runner's format.

For one matrix set (a stratification, possibly without a cohort exclusion's
patients; see cohort_exclusions), from the count tables of count_transitions:

1. Per category, the observed untreated matrix is rescaled from its mean
   observation interval (about six weeks) to the simulation step through the
   matrix logarithm: P_0 = expm(logm(P_observed) * step / interval).
2. Per (category, action) with observed transitions, T is the maximum
   likelihood additive shift: (P_0 + T) compounded over k steps, with
   k = round(mean treated interval / step), best explains the observed counts.
3. The entries are pickled for simulation/runner.py, 'None' first per category:

    category, action, P_0, T (zero for 'None'), log_likelihood (NaN for
    'None'), n_transitions, delta_days_P0, delta_days_treatment,
    n_compound_steps, simulation_interval_days, states, states_short,
    stratification_mode

A (category, action) without observed transitions (including one that
count_transitions.without_unestimable_actions left unfitted) has no entry; the
runner then treats the action as not fitted for that category. Per Tenet 3 there are
no fallbacks: a missing category, interval or fit raises.
"""

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import expm, logm
from scipy.optimize import minimize

from data_processing.aacr_genie_nsclc.count_transitions import (
    ACTIONS,
    DEATH_STATE,
    STATES,
    STRATIFICATIONS,
    UNTREATED_ACTION,
)

STATES_SHORT = ["PD", "DC", "D"]
STATE_INDEX = {state: state_index for state_index, state in enumerate(STATES)}
DEATH_STATE_INDEX = STATE_INDEX[DEATH_STATE]
NUMBER_OF_STATES = len(STATES)


@dataclass(frozen=True)
class FittingParameters:
    """Numerical parameters of the P_0 rescaling and the fit of T.

    Every field comes from the `fitting` section of the pipeline YAML (Tenet 3);
    see pipeline.yaml for what each one does.
    """

    matrix_logarithm_entry_floor: float
    matrix_logarithm_imaginary_tolerance: float
    likelihood_probability_floor: float
    maximum_likelihood_iterations: int
    initial_guess_seed: int
    initial_guess_scale: float
    row_sum_correction_threshold: float


# ======================================================================
# Matrix helpers (generic)
# ======================================================================


def project_to_stochastic(matrix: np.ndarray) -> np.ndarray:
    """Clip to [0, 1], row-normalize, make Death absorbing."""
    projected = np.clip(matrix, 0.0, 1.0)
    for row_index in range(NUMBER_OF_STATES):
        if row_index == DEATH_STATE_INDEX:
            projected[row_index, :] = 0.0
            projected[row_index, DEATH_STATE_INDEX] = 1.0
            continue
        row_sum = projected[row_index].sum()
        if row_sum == 0:
            raise ValueError(f"Row {row_index} has no probability mass left")
        projected[row_index] /= row_sum
    return projected


def rescale_to_interval(
    transition_matrix: np.ndarray,
    source_interval_days: float,
    target_interval_days: float,
    matrix_logarithm_entry_floor: float,
    matrix_logarithm_imaginary_tolerance: float,
) -> np.ndarray:
    """The transition matrix over target_interval_days, through the matrix logarithm.

    Uses expm(logm(P) * target / source), then projects to a stochastic matrix.
    Raises if the logarithm is not real (P is not embeddable in continuous time).
    """
    if not source_interval_days > 0:
        raise ValueError(f"Invalid source interval: {source_interval_days!r} days")
    floored_matrix = np.clip(
        transition_matrix.copy(), matrix_logarithm_entry_floor, None
    )
    for row_index in range(NUMBER_OF_STATES):
        if row_index == DEATH_STATE_INDEX:
            floored_matrix[row_index, :] = 0.0
            floored_matrix[row_index, DEATH_STATE_INDEX] = 1.0
        else:
            floored_matrix[row_index] /= floored_matrix[row_index].sum()

    matrix_logarithm = logm(floored_matrix)
    largest_imaginary_part = np.max(np.abs(np.imag(matrix_logarithm)))
    if largest_imaginary_part > matrix_logarithm_imaginary_tolerance:
        raise ValueError(
            f"Matrix logarithm has imaginary parts up to {largest_imaginary_part:.3e}; "
            "the matrix is not embeddable in continuous time"
        )
    generator = matrix_logarithm.real / source_interval_days
    rescaled_matrix = expm(generator * target_interval_days).real
    return project_to_stochastic(rescaled_matrix)


# ======================================================================
# Count-table readers
# ======================================================================


def count_weighted_mean_interval_days(cells: pd.DataFrame) -> float:
    """Mean days between the two events of a pair, over the cells' pairs."""
    cells_with_pairs = cells.dropna(subset=["delta_days_mean"])
    if cells_with_pairs.empty:
        raise ValueError("No cell has an observed pair, so no interval")
    return float(
        np.average(
            cells_with_pairs["delta_days_mean"],
            weights=cells_with_pairs["count"].astype(float),
        )
    )


def observed_baseline_matrix(
    untreated_cells: pd.DataFrame, category: str
) -> Tuple[np.ndarray, float, int]:
    """(observed untreated matrix, its mean interval in days, its pair count)."""
    category_cells = untreated_cells[untreated_cells["category"] == category]
    if category_cells.empty:
        raise ValueError(f"No untreated transitions for category {category!r}")
    observed_matrix = np.zeros((NUMBER_OF_STATES, NUMBER_OF_STATES))
    for _, cell in category_cells.iterrows():
        observed_matrix[
            STATE_INDEX[cell["from_state"]], STATE_INDEX[cell["to_state"]]
        ] = cell["prob"]
    observed_matrix = project_to_stochastic(observed_matrix)
    return (
        observed_matrix,
        count_weighted_mean_interval_days(category_cells),
        int(category_cells["n_transitions"].max()),
    )


def treated_cells_of(
    treated_cells: pd.DataFrame, category: str, action: str
) -> pd.DataFrame:
    """The count-table cells of one (category, action)."""
    return treated_cells[
        (treated_cells["category"] == category)
        & (treated_cells["action_class"] == action)
    ]


def observed_transition_counts(cells: pd.DataFrame) -> List[Tuple[int, int, float]]:
    """(from index, to index, count) of every cell with observed pairs."""
    return [
        (STATE_INDEX[from_state], STATE_INDEX[to_state], float(count))
        for from_state, to_state, count in zip(
            cells["from_state"], cells["to_state"], cells["count"]
        )
        if count > 0
    ]


# ======================================================================
# Maximum likelihood
# ======================================================================


def fit_additive_tuning_matrix(
    weekly_baseline_matrix: np.ndarray,
    transition_counts: List[Tuple[int, int, float]],
    number_of_compound_steps: int,
    fitting_parameters: FittingParameters,
) -> Tuple[np.ndarray, float]:
    """(T, log-likelihood) maximizing the likelihood of the observed counts.

    Model: P_weekly = rownorm(clip(P_0 + T)), P_observed = P_weekly ** k.
    """
    if not transition_counts:
        raise ValueError("No observed transitions to fit")
    likelihood_probability_floor = fitting_parameters.likelihood_probability_floor
    initial_guess = (
        np.random.default_rng(
            seed=fitting_parameters.initial_guess_seed
        ).standard_normal((NUMBER_OF_STATES, NUMBER_OF_STATES))
        * fitting_parameters.initial_guess_scale
    )

    def negative_log_likelihood(flat_additive_matrix: np.ndarray) -> float:
        additive_matrix = flat_additive_matrix.reshape(
            NUMBER_OF_STATES, NUMBER_OF_STATES
        )
        weekly_matrix = np.clip(
            weekly_baseline_matrix + additive_matrix, likelihood_probability_floor, 1.0
        )
        for row_index in range(NUMBER_OF_STATES):
            if row_index == DEATH_STATE_INDEX:
                weekly_matrix[row_index, :] = 0.0
                weekly_matrix[row_index, DEATH_STATE_INDEX] = 1.0
            else:
                weekly_matrix[row_index] /= weekly_matrix[row_index].sum()
        observed_matrix = (
            np.linalg.matrix_power(weekly_matrix, number_of_compound_steps)
            if number_of_compound_steps > 1
            else weekly_matrix
        )
        log_likelihood = 0.0
        for from_index, to_index, count in transition_counts:
            log_likelihood += count * np.log(
                max(observed_matrix[from_index, to_index], likelihood_probability_floor)
            )
        return -log_likelihood

    # Keep every entry of P_0 + T in [0, 1]
    bounds = [
        (
            -weekly_baseline_matrix[row_index, column_index],
            1.0 - weekly_baseline_matrix[row_index, column_index],
        )
        for row_index in range(NUMBER_OF_STATES)
        for column_index in range(NUMBER_OF_STATES)
    ]
    optimization_result = minimize(
        negative_log_likelihood,
        initial_guess.flatten(),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": fitting_parameters.maximum_likelihood_iterations},
    )

    additive_matrix = optimization_result.x.reshape(NUMBER_OF_STATES, NUMBER_OF_STATES)
    # Known issue: the likelihood above row-normalizes P_0 + T, so this shift
    # moves the effective matrix away from the optimum it found.
    for row_index in range(NUMBER_OF_STATES):
        if row_index == DEATH_STATE_INDEX:
            additive_matrix[row_index, :] = 0.0
            continue
        row_sum = additive_matrix[row_index].sum()
        if abs(row_sum) > fitting_parameters.row_sum_correction_threshold:
            additive_matrix[row_index] -= row_sum / NUMBER_OF_STATES
    return additive_matrix, -float(optimization_result.fun)


# ======================================================================
# One stratification
# ======================================================================


def fit_matrices(
    work_directory: Path,
    stratification: str,
    matrix_set_name: str,
    simulation_interval_days: int,
    fitting_parameters: FittingParameters,
) -> List[Dict]:
    """Every entry of one matrix set, from its count tables in the work directory."""
    return fit_matrices_from_count_tables(
        pd.read_parquet(work_directory / f"P0_nsclc_3state_{matrix_set_name}.parquet"),
        pd.read_parquet(work_directory / f"T_nsclc_3state_{matrix_set_name}.parquet"),
        stratification,
        matrix_set_name,
        simulation_interval_days,
        fitting_parameters,
    )


def fit_matrices_from_count_tables(
    untreated_cells: pd.DataFrame,
    treated_cells: pd.DataFrame,
    stratification: str,
    matrix_set_name: str,
    simulation_interval_days: int,
    fitting_parameters: FittingParameters,
) -> List[Dict]:
    """Every entry of one matrix set of a stratification (see the module docstring),
    from its untreated and treated count tables (count_transitions.count_table)."""
    if stratification not in STRATIFICATIONS:
        raise ValueError(
            f"Unknown stratification {stratification!r}; expected one of "
            f"{list(STRATIFICATIONS)}"
        )
    stratification_specification = STRATIFICATIONS[stratification]
    categories = stratification_specification["categories"]
    categories_without_cells = [
        category
        for category in categories
        if category not in set(untreated_cells["category"])
    ]
    if categories_without_cells:
        raise ValueError(
            f"{matrix_set_name}: no untreated transitions for categories "
            f"{categories_without_cells}"
        )
    observed_actions = [
        action for action in ACTIONS if action in set(treated_cells["action_class"])
    ]

    print(
        f"Stratification: {stratification} ({stratification_specification['description']})"
    )
    print(f"Matrix set: {matrix_set_name}")
    print(f"Categories: {categories}")
    print(f"Actions: {observed_actions}")
    print(f"Simulation interval: {simulation_interval_days} days")
    print(f"Fitting parameters: {fitting_parameters}")
    print("=" * 70)

    entries: List[Dict] = []
    for category in categories:
        observed_matrix, baseline_interval_days, number_of_untreated_pairs = (
            observed_baseline_matrix(untreated_cells, category)
        )
        weekly_baseline_matrix = rescale_to_interval(
            observed_matrix,
            baseline_interval_days,
            simulation_interval_days,
            fitting_parameters.matrix_logarithm_entry_floor,
            fitting_parameters.matrix_logarithm_imaginary_tolerance,
        )
        print(f"\nCategory: {category}")
        print(
            f"  P_0 observation interval: {baseline_interval_days:.1f} days "
            f"(n_trans={number_of_untreated_pairs})"
        )
        print("  P_0 (weekly scale):")
        _print_matrix(weekly_baseline_matrix, indent=4)

        entries.append(
            {
                "category": category,
                "action": UNTREATED_ACTION,
                "P_0": weekly_baseline_matrix,
                "T": np.zeros((NUMBER_OF_STATES, NUMBER_OF_STATES)),
                "log_likelihood": float("nan"),
                "n_transitions": number_of_untreated_pairs,
                "delta_days_P0": float(baseline_interval_days),
                "delta_days_treatment": float(baseline_interval_days),
                "n_compound_steps": 1,
                "simulation_interval_days": simulation_interval_days,
                "states": STATES,
                "states_short": STATES_SHORT,
            }
        )

        for action in observed_actions:
            cells = treated_cells_of(treated_cells, category, action)
            transition_counts = observed_transition_counts(cells)
            if not transition_counts:
                print(f"  [skip {action}] no transitions for ({category}, {action})")
                continue
            treated_interval_days = count_weighted_mean_interval_days(cells)
            number_of_compound_steps = round(
                treated_interval_days / simulation_interval_days
            )
            if number_of_compound_steps < 1:
                raise ValueError(
                    f"({category}, {action}): mean interval {treated_interval_days:.1f}"
                    f" days is under half a {simulation_interval_days}-day step"
                )
            additive_matrix, log_likelihood = fit_additive_tuning_matrix(
                weekly_baseline_matrix,
                transition_counts,
                number_of_compound_steps,
                fitting_parameters,
            )
            number_of_treated_pairs = sum(count for _, _, count in transition_counts)
            entries.append(
                {
                    "category": category,
                    "action": action,
                    "P_0": weekly_baseline_matrix,
                    "T": additive_matrix,
                    "log_likelihood": float(log_likelihood),
                    "n_transitions": int(number_of_treated_pairs),
                    "delta_days_P0": float(baseline_interval_days),
                    "delta_days_treatment": float(treated_interval_days),
                    "n_compound_steps": int(number_of_compound_steps),
                    "simulation_interval_days": simulation_interval_days,
                    "states": STATES,
                    "states_short": STATES_SHORT,
                }
            )
            print(
                f"  {action:<16s}  delta_tx={treated_interval_days:5.1f}d  "
                f"k={number_of_compound_steps:<2d}  n={number_of_treated_pairs:>7.1f}  "
                f"log_lik={log_likelihood:10.2f}"
            )
            print(f"    T_weekly (additive shift per {simulation_interval_days}d):")
            _print_matrix(additive_matrix, indent=6)

    for entry in entries:
        entry["stratification_mode"] = stratification
    return entries


def save_matrices(entries: List[Dict], matrices_path: Path) -> None:
    """Pickle the entries (the file the simulation runner reads)."""
    with open(matrices_path, "wb") as matrices_file:
        pickle.dump(entries, matrices_file)
    print(f"\nSaved {len(entries)} entries to {matrices_path}")


def _print_matrix(matrix: np.ndarray, indent: int) -> None:
    for row in matrix:
        print(" " * indent + "  ".join(f"{value:+.4f}" for value in row))
