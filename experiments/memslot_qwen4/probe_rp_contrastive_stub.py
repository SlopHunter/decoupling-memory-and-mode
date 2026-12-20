#!/usr/bin/env python3
"""probe_rp_contrastive_stub.py — Test Pre-Encoded Contrastive Template Stubs for Independent Character Slots.

Hypothesis:
  In probe_rp_mech_fixes.py, independent sheets bled (8 bleeds) while 3CHAR_JOINT_1PASS hit
  12/12 vitals, 3/3 vaults, 0 bleeds — and carrying ONLY DeltaNet S (FIX2C) only got halfway (6 bleeds).
  Therefore, encode-time QSA cross-attention to a prior sheet with the SAME schema is what flips
  Qwen 4 from lazy generic keys ("Height:") into contrastive entity-bound keys ("Oswin's Height:").

Tests 3 zero-reformatting, 100%-independent-encode template-stub strategies on [c01, c06, c08] (9 queries):
  1. STUB_1DUMMY        : Same 1 compact (~350-tok) dummy character sheet prepended (and dropped) for all 3 sheets
  2. STUB_2DUMMY        : Same 2 compact (~700-tok) dummy character sheets prepended (and dropped) for all 3 sheets
  3. STUB_DISTINCT_TIER : Different dummy template counts/identities per slot (c01 after 1 dummy, c06 after 2, c08 after 3)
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
    generate_with_cache,
    score_answer,
)
from probe_rp_mechanistic import build_3char_queries
from probe_rp_mech_fixes import encode_with_hooks

OUT_JSON = ROOT / "results" / "qwen4_rp_contrastive_stub.json"

DUMMY_SHEETS = [
    """# Aldric Vane

## Vitals & Quick Reference
Alias: Glassmaker
Age: 47
Height: 172 cm (5'7¾")
Weight: 71 kg (156 lb)
Eyes: Amber
Hair: Silver-streaked black, cropped short
Distinguishing Mark: Ink-stained knuckles on the left hand
Birthplace: Verdigris Reach, Lumen
Affiliation: Optical Guild
Primary Weapon: Prism-spike, a weighted brass plumb-bob on braided wire
Allergy / Weakness: Cedar resin (severe hives)
Favorite Drink: Mulled juniper wine

## Appearance & Mannerisms
He keeps his spectacles clipped to his lapel and speaks in clipped, measured sentences.

## Inventory, Quarters & Assets
His workroom sits above the lens-grinding yard. The brass strongbox under his lathe uses Guild locker code OG-9042-AV.

## Recent Session History & Field Logs

### Log — 11 Thaw 1187 AR
He met the courier behind the dry kiln and gave the passphrase "silver over slag" before taking the lens ledger. His former partner Corwin stole his grinding formula and left a chemical burn across his left wrist.
""",
    """# Seraphina Korr

## Vitals & Quick Reference
Alias: Bellwether
Age: 39
Height: 164 cm (5'4½")
Weight: 59 kg (130 lb)
Eyes: Hazel
Hair: Auburn, pinned with bone combs
Distinguishing Mark: Forked scar beneath the chin
Birthplace: Saltmere Basin, Lumen
Affiliation: Harbor Pilots' Association
Primary Weapon: Tideline, a short boarding cutlass with a brass basket hilt
Allergy / Weakness: Raw wool (contact rash)
Favorite Drink: Ginger beer with lime

## Appearance & Mannerisms
She walks with a rolling deck-stride even on dry flagstones and taps her compass case while listening.

## Inventory, Quarters & Assets
Her chart-chest at the pilot house is locked with Harbor slip code HP-4418-SK.

## Recent Session History & Field Logs

### Log — 4 Emberwane 1187 AR
She paid 1,950 crowns in hush money to the chandler and whispered "red buoys at midnight" at the breakwater gate. Her first mate Daven sabotaged her rudder chain during the squall, costing her two ribs.
""",
    """# Corvus Bram

## Vitals & Quick Reference
Alias: Ashwright
Age: 51
Height: 186 cm (6'1")
Weight: 88 kg (194 lb)
Eyes: Dark brown
Hair: Bald with a grey beard
Distinguishing Mark: Missing left earlobe
Birthplace: Cinderfell Foundry, Lumen
Affiliation: Stokers' Cooperative
Primary Weapon: Clinker, a long-handled furnace rake with a sharpened edge
Allergy / Weakness: Coal-tar fumes (wheezing)
Favorite Drink: Salted buttermilk

## Appearance & Mannerisms
He smells permanently of coke smoke and folds his heavy hands across his apron whenever anyone asks about the boilers.

## Inventory, Quarters & Assets
His foundry locker behind Furnace Four opens with Cooperative code FC-7823-CB.

## Recent Session History & Field Logs

### Log — 15 Frostmonth 1187 AR
He buried 6,400 scrip under the slag heap using the dead-drop phrase "cold grates before dawn." His foreman Halvor sealed the damper while he was inside the flue, scorching his right shoulder.
""",
]




