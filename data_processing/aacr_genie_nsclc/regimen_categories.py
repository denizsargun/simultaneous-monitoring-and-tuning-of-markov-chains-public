# Copyright (c) 2025-2026 Deniz Sargun
# SPDX-License-Identifier: AGPL-3.0-only

"""
Regimen category: a regimen's drug string to an NCCN-aligned category.

This is the classifier that produced the published matrices.

A regimen string listed in NCCN_CATEGORY_BY_REGIMEN gets its category; any other
is classified by the drug classes it mentions. "Other" means no drug class
applies, including a regimen without a drug string.
"""

import re

import pandas as pd

NCCN_CATEGORY_BY_REGIMEN = {
    # --- Targeted TKIs (driver-matched, per NCCN NSCL-J page 2) ---
    # EGFR Exon 19 Del / L858R
    "Erlotinib Hydrochloride": "EGFR TKI",
    "Gefitinib": "EGFR TKI",
    "Afatinib Dimaleate": "EGFR TKI",
    "Osimertinib": "EGFR TKI",
    "Dacomitinib": "EGFR TKI",
    # ALK
    "Crizotinib": "ALK/ROS1 TKI",
    "Ceritinib": "ALK/ROS1 TKI",
    "Alectinib": "ALK/ROS1 TKI",
    "Brigatinib": "ALK/ROS1 TKI",
    "Lorlatinib": "ALK/ROS1 TKI",
    # ROS1
    "Entrectinib": "ALK/ROS1 TKI",
    # BRAF V600E
    "Dabrafenib": "BRAF/MEK",
    "Dabrafenib, Trametinib": "BRAF/MEK",
    "Trametinib": "BRAF/MEK",
    # KRAS G12C
    "Sotorasib": "KRAS G12C",
    "Adagrasib": "KRAS G12C",
    # MET Exon 14
    "Capmatinib Hydrochloride": "MET TKI",
    "Tepotinib Hydrochloride": "MET TKI",
    # RET
    "Selpercatinib": "RET TKI",
    "Pralsetinib": "RET TKI",
    # NTRK
    "Larotrectinib Sulfate": "NTRK TKI",
    # HER2
    "Fam-Trastuzumab Deruxtecan-Nxki": "HER2 targeted",
    # --- IO monotherapy (NCCN NSCL-J pages 3-4) ---
    "Pembrolizumab": "IO mono",
    "Nivolumab": "IO mono",
    "Atezolizumab": "IO mono",
    "Durvalumab": "IO mono",
    "Cemiplimab": "IO mono",
    # --- IO + IO ---
    "Ipilimumab, Nivolumab": "IO + IO (Nivo/Ipi)",
    "Nivolumab, Ipilimumab": "IO + IO (Nivo/Ipi)",
    # --- IO + Chemo (Adenocarcinoma backbone, NCCN NSCL-J page 3) ---
    "Carboplatin, Pembrolizumab, Pemetrexed Disodium": "IO + Chemo",
    "Cisplatin, Pembrolizumab, Pemetrexed Disodium": "IO + Chemo",
    "Carboplatin, Atezolizumab, Pemetrexed Disodium": "IO + Chemo",
    "Atezolizumab, Bevacizumab, Carboplatin, Paclitaxel": "IO + Chemo + VEGF",
    "Carboplatin, Nivolumab, Pemetrexed Disodium": "IO + Chemo",
    # --- IO + Chemo (Squamous backbone) ---
    "Carboplatin, Paclitaxel, Pembrolizumab": "IO + Chemo (Sq)",
    "Carboplatin, Nab-Paclitaxel, Pembrolizumab": "IO + Chemo (Sq)",
    # --- Chemo + VEGF ---
    "Bevacizumab, Carboplatin, Pemetrexed Disodium": "Chemo + VEGF",
    "Bevacizumab, Cisplatin, Pemetrexed Disodium": "Chemo + VEGF",
    "Bevacizumab, Pemetrexed Disodium": "Chemo + VEGF (maint)",
    "Bevacizumab, Carboplatin, Paclitaxel": "Chemo + VEGF",
    # --- Platinum doublets (non-squamous) ---
    "Carboplatin, Pemetrexed Disodium": "Platinum doublet",
    "Cisplatin, Pemetrexed Disodium": "Platinum doublet",
    # --- Platinum doublets (squamous / other) ---
    "Carboplatin, Paclitaxel": "Platinum doublet",
    "Cisplatin, Etoposide": "Platinum doublet",
    "Carboplatin, Gemcitabine Hydrochloride": "Platinum doublet",
    "Cisplatin, Vinorelbine Tartrate": "Platinum doublet",
    "Cisplatin, Gemcitabine Hydrochloride": "Platinum doublet",
    "Carboplatin, Vinorelbine Tartrate": "Platinum doublet",
    "Carboplatin, Etoposide": "Platinum doublet",
    "Carboplatin, Nab-Paclitaxel": "Platinum doublet",
    # --- Single-agent chemo ---
    "Pemetrexed Disodium": "Single-agent chemo",
    "Docetaxel": "Single-agent chemo",
    "Gemcitabine Hydrochloride": "Single-agent chemo",
    "Vinorelbine Tartrate": "Single-agent chemo",
    "Paclitaxel": "Single-agent chemo",
    "Etoposide": "Single-agent chemo",
    "Nab-Paclitaxel": "Single-agent chemo",
    # --- Docetaxel + Ramucirumab (NCCN subsequent therapy) ---
    "Docetaxel, Ramucirumab": "Docetaxel + Ramucirumab",
    # --- VEGF mono ---
    "Bevacizumab": "VEGF mono",
    "Ramucirumab": "VEGF mono",
    # --- Non-NSCLC drugs appearing in data (likely for other cancers) ---
    "Anastrozole": "Non-NSCLC",
    "Tamoxifen Citrate": "Non-NSCLC",
    "Letrozole": "Non-NSCLC",
    # --- Investigational ---
    "Investigational Drug": "Investigational",
    "Investigational Drug, Investigational Drug": "Investigational",
}


TARGETED_KINASE_INHIBITOR_PATTERN = re.compile(
    r"(erlotinib|osimertinib|afatinib|gefitinib|dacomitinib|crizotinib|"
    r"alectinib|ceritinib|brigatinib|lorlatinib|entrectinib|sotorasib|"
    r"adagrasib|dabrafenib|trametinib|capmatinib|tepotinib|selpercatinib|"
    r"pralsetinib|larotrectinib)",
    re.I,
)
IMMUNOTHERAPY_PATTERN = re.compile(
    r"(pembrolizumab|nivolumab|atezolizumab|durvalumab|ipilimumab|cemiplimab)",
    re.I,
)
CHEMOTHERAPY_PATTERN = re.compile(
    r"(carboplatin|cisplatin|pemetrexed|paclitaxel|docetaxel|gemcitabine|"
    r"etoposide|vinorelbine)",
    re.I,
)
ANTI_VEGF_PATTERN = re.compile(r"(bevacizumab|ramucirumab)", re.I)
INVESTIGATIONAL_PATTERN = re.compile(r"investigational", re.I)
PLATINUM_DRUG_NAMES = ["carboplatin", "cisplatin"]
UNCLASSIFIED_REGIMEN_CATEGORY = "Other"

# Every category nccn_regimen_category can return
REGIMEN_CATEGORIES = set(NCCN_CATEGORY_BY_REGIMEN.values()) | {
    "Other TKI",
    "IO + Chemo",
    "IO mono",
    "Chemo + VEGF",
    "Platinum doublet",
    "Single-agent chemo",
    "VEGF mono",
    "Investigational",
    UNCLASSIFIED_REGIMEN_CATEGORY,
}


def nccn_regimen_category(regimen_drugs) -> str:
    """NCCN-aligned category of a regimen's drug string (see the module docstring)."""
    if pd.isna(regimen_drugs):
        return UNCLASSIFIED_REGIMEN_CATEGORY
    regimen_text = str(regimen_drugs).strip()
    if regimen_text in NCCN_CATEGORY_BY_REGIMEN:
        return NCCN_CATEGORY_BY_REGIMEN[regimen_text]

    has_immunotherapy = bool(IMMUNOTHERAPY_PATTERN.search(regimen_text))
    has_chemotherapy = bool(CHEMOTHERAPY_PATTERN.search(regimen_text))
    has_targeted_kinase_inhibitor = bool(
        TARGETED_KINASE_INHIBITOR_PATTERN.search(regimen_text)
    )
    has_anti_vegf = bool(ANTI_VEGF_PATTERN.search(regimen_text))

    if has_targeted_kinase_inhibitor:
        return "Other TKI"
    if has_immunotherapy and has_chemotherapy:
        return "IO + Chemo"
    if has_immunotherapy:
        return "IO mono"
    if has_chemotherapy and has_anti_vegf:
        return "Chemo + VEGF"
    if has_chemotherapy:
        if any(drug_name in regimen_text.lower() for drug_name in PLATINUM_DRUG_NAMES):
            return "Platinum doublet"
        return "Single-agent chemo"
    if has_anti_vegf:
        return "VEGF mono"
    if INVESTIGATIONAL_PATTERN.search(regimen_text):
        return "Investigational"
    return UNCLASSIFIED_REGIMEN_CATEGORY
