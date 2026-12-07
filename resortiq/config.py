"""All settings in one place. Change values here, not inside functions."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PREPROCESSING_DIR = ROOT / "uc1" / "preprocessing"   # team's data preprocessing (cleaning rules live there)
RAW_DATA = ROOT / "uc1" / "data" / "raw" / "hotels.csv"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"

# --- Forecast ---
HORIZON_DAYS = 90                  # forecast length and holdout length
INTERVAL_QUANTILES = (0.10, 0.90)  # 80% prediction interval from holdout residuals

# --- Features (every feature for night t uses only data known HORIZON_DAYS before t) ---
LAG_DAYS = (357, 364, 371)          # same weekday last year, and one week either side
RECENT_WINDOW_DAYS = 28             # "recent level" and booking-stats window
PEAK_MONTHS = (7, 8)                # July and August
HOLIDAY_COUNTRY = "PT"              # both hotels are in Portugal
SOURCE_MARKETS = ("GB", "ES", "FR", "DE", "IE", "IT")  # main foreign guest countries
HOLIDAY_DISTANCE_CAP = 30

# --- Models ---
SEASONAL_LAG_DAYS = 364             # baseline: same weekday 52 weeks earlier
RANDOM_STATE = 42

# --- Recommendations ---
# Demand is judged against each hotel's own history (capacity = busiest night ever).
SELLOUT_OCCUPANCY = 97.0            # % at or above: sell-out risk
HIGH_QUANTILE = 0.75                # at or above the hotel's 75th percentile: peak -> raise rates
LOW_QUANTILE = 0.25                 # below the hotel's 25th percentile: soft -> promotion
RISING_TREND_PTS = 5.0              # weekly average change (points) that counts as rising / easing
WIDE_INTERVAL_PTS = 25.0            # 80% range wider than this: review closer to the date
ROOMS_PER_HOUSEKEEPER = 15          # staffing rule of thumb
