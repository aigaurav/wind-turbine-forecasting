"""Download the Wind Turbine SCADA dataset (T1.csv) into data/raw/ and verify its checksum."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wind_forecast.data import download

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="re-download even if the file exists")
    download(force=ap.parse_args().force)
