import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def raw_scada():
    """Three days of synthetic SCADA with a gap, a duplicate-free index and realistic ranges."""
    rng = np.random.default_rng(0)
    ts = pd.date_range("2018-03-01", periods=432, freq="10min")
    ws = np.clip(8 + 3 * np.sin(np.arange(432) / 40) + rng.normal(0, 0.4, 432), 0, 25)
    theo = np.clip((ws - 3.5) / 9 * 3600, 0, 3600)
    power = np.clip(theo + rng.normal(0, 60, 432), -5, 3618)
    df = pd.DataFrame({"timestamp": ts, "power": power, "wind_speed": ws, "theoretical_power": theo,
                       "wind_direction": rng.uniform(0, 360, 432)})
    return df.drop(index=range(200, 205)).reset_index(drop=True)  # 50-minute gap
