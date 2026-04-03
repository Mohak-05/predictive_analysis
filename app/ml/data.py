from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from .constants import CONTEXT_COLUMNS, FEATURE_COLUMNS


def load_lending_club_data(path: str | Path, nrows: Optional[int] = None) -> pd.DataFrame:
    use_columns = FEATURE_COLUMNS + CONTEXT_COLUMNS + ["loan_status"]
    return pd.read_csv(
        path,
        usecols=lambda c: c in use_columns,
        nrows=nrows,
        low_memory=False,
    )
