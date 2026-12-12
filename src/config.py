"""Environment loading and tunable constants for the Talent Market Scout Agent."""

import os

from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
ADZUNA_APP_ID = os.environ.get("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.environ.get("ADZUNA_APP_KEY", "")

# Adzuna only serves these 19 country codes as of the current API (verified against
# the live OpenAPI spec). Any location that can't be mapped to one of these is treated
# as unsupported and routed into the clarification pause rather than guessed.
SUPPORTED_COUNTRIES = {
    "gb", "us", "at", "au", "be", "br", "ca", "ch", "de", "es",
    "fr", "in", "it", "mx", "nl", "nz", "pl", "sg", "za",
}

# Skill extraction is batched to stay within context window on large result sets.
BATCH_SIZE = 50

# Hard cap on how many tool calls the fetch loop may make per run, so a model that
# keeps calling the tool can't spin the graph indefinitely.
MAX_TOOL_CALLS = 8

# Hard cap on deduped postings kept for analysis (most recent kept if truncated).
MAX_POSTINGS = 400

# Below this many local-currency units, a salary figure is treated as hourly rather
# than annual and is annualized for stats purposes only (raw posting fields untouched).
HOURLY_SALARY_THRESHOLD = 1000
ANNUAL_HOURS = 2080

# Confidence-tag thresholds: number of postings backing an insight.
CONFIDENCE_HIGH_MIN = 30
CONFIDENCE_MEDIUM_MIN = 10

# Hiring-outlook heuristic thresholds.
MANY_EMPLOYERS = 15
FEW_EMPLOYERS = 5
LOW_CONCENTRATION_PCT = 25.0
HIGH_CONCENTRATION_PCT = 50.0

# Search-plan defaults.
DEFAULT_DATE_RANGE_DAYS = 30
DEFAULT_TARGET_COUNT = 150
MAX_BROADEN_ATTEMPTS = 2
BROADEN_DATE_RANGE_STEP = 15
MAX_DATE_RANGE_DAYS = 90
