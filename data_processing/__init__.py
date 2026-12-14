# Copyright (c) 2025-2026 Deniz Sargun
# SPDX-License-Identifier: AGPL-3.0-only

"""
Data-set specific steps that turn raw data into matrix files.

Each subpackage is one application. The simulation core (agents, environment,
core, simulation) never imports from here (Tenet 5); it only reads the matrix
files these steps write.
"""
