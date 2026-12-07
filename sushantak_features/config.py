"""Feature-engineering settings.

Every feature for night t uses only data known HORIZON_DAYS before t, so all lags must be >= HORIZON_DAYS.
"""

from kshitiz_preprocessing.config import HORIZON_DAYS, OUTPUT_DIR  # noqa: F401  (shared values)

LAG_DAYS = (357, 364, 371)      # same weekday last year, and one week either side
RECENT_WINDOW_DAYS = 28         # length of the "recent level" and booking-stats windows
PEAK_MONTHS = (7, 8)            # July and August: summer peak in Portugal
HOLIDAY_COUNTRY = "PT"          # both hotels are in Portugal
SOURCE_MARKETS = ("PT", "GB", "FR", "ES", "DE")  # largest guest countries in the data
HOLIDAY_DISTANCE_CAP = 30       # days-to/since-holiday values above this are capped
