"""Shared paths and preprocessing settings. Other modules import the shared values from here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw" / "hotels.csv"
OUTPUT_DIR = ROOT / "outputs"

HORIZON_DAYS = 90          # forecast length and holdout length (shared by every module)
WARMUP_DAYS = 14           # first days undercount guests who arrived before the data starts
MAX_VALID_ADR = 1000.0     # nightly rate above this is treated as a data-entry error
