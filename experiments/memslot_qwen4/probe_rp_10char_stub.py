#!/usr/bin/env python3
"""probe_rp_10char_stub.py — Full 10-Character (46.4k tok) Verification of Contrastive Template Stubs.

Compares against DIRECT_WHOLE baseline (9/59 = 15.3%, 18 bleeds) on all 22 queries across all 10 x 4.6k sheets:
  1. FULL10_STUB_2DUMMY   : 100% independent encode of each 4.6k sheet after 2 compact realistic dummy sheets (dropped)
  2. FULL10_STUB_2GENERIC : 100% independent encode after 2 ultra-generic schema-derived placeholder sheets (dropped)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "0")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps"))
sys.path.insert(0, str(ROOT / "experiments" / "memslot_qwen4"))

import torch

from qwen4_qsa10_engine import (
    get_qsa10_header_and_query_ids,
    load_qwen4_qsa10,
    mount_qsa10_direct,
)
from probe_rp_charsheets import (
    RP_DIR,
    build_bleed_signatures,
    build_queries,
    generate_with_cache,
    score_answer,
)
from probe_rp_mech_fixes import encode_with_hooks
from probe_rp_contrastive_stub import DUMMY_SHEETS

OUT_JSON = ROOT / "results" / "qwen4_rp_10char_stub.json"

# Ultra-generic schema-only placeholder entries (what an automated "upload schema -> generate 2 placeholders" tool would build!)
GENERIC_PLACEHOLDERS = [
    """# Character Placeholder Alpha

## Vitals & Quick Reference
Alias: Example Alias One
Age: 30
Height: 170 cm (5'7")
Weight: 68 kg (150 lb)
Eyes: Brown
Hair: Dark brown, medium length
Distinguishing Mark: Small scar on left cheek
Birthplace: North District
Affiliation: Civic Guild
Primary Weapon: Iron Shortblade, a standard utility blade
Allergy / Weakness: Pollen
Favorite Drink: Spiced apple tea

## Appearance & Mannerisms
A plain placeholder description of posture, clothing, and daily habits for schema entry one.

## Personality, Beliefs & Flaws
A brief placeholder summary of temperament, outlook, and personal flaws for schema entry one.

## Early Life & Backstory
A placeholder background summary covering upbringing and career milestones for schema entry one.

## Relationships & Debts
Placeholder notes on allies, rivals, and favors owed for schema entry one.

## Inventory, Quarters & Assets
Standard equipment and storage notes. Personal locker code: EX-1001-AA.

## Recent Session History & Field Logs

### Log — 1 Firstmonth 1180 AR
Placeholder log entry for schema entry one. Recorded passphrase "placeholder phrase one" and noted a minor old injury from a past dispute.
""",
    """# Character Placeholder Beta

## Vitals & Quick Reference
Alias: Example Alias Two
Age: 42
Height: 182 cm (5'11¾")
Weight: 80 kg (176 lb)
Eyes: Green
Hair: Blonde, tied back
Distinguishing Mark: Tattoo on right forearm
Birthplace: South Harbor
Affiliation: Merchant Compact
Primary Weapon: Oak Quarterstaff, a brass-capped walking staff
Allergy / Weakness: Peanuts
Favorite Drink: Black coffee

## Appearance & Mannerisms
A plain placeholder description of posture, clothing, and daily habits for schema entry two.

## Personality, Beliefs & Flaws
A brief placeholder summary of temperament, outlook, and personal flaws for schema entry two.

## Early Life & Backstory
A placeholder background summary covering upbringing and career milestones for schema entry two.

## Relationships & Debts
Placeholder notes on allies, rivals, and favors owed for schema entry two.

## Inventory, Quarters & Assets
Standard equipment and storage notes. Personal vault code: EX-2002-BB.

## Recent Session History & Field Logs

### Log — 2 Secondmonth 1180 AR
Placeholder log entry for schema entry two. Recorded debt of 500 coins and passphrase "placeholder phrase two" along with a betrayal by a former colleague.
""",
]




