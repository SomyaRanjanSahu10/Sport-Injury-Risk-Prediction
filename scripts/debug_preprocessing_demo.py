"""Demonstrate pdb debugging for the preprocessing workflow.

Run:
    python scripts/debug_preprocessing_demo.py
Then use pdb commands such as n, p df.head(), p split.numeric_features, c.
"""

import pdb

from sports_injury.data_loader import generate_sample_dataset
from sports_injury.preprocessing import prepare_features


def main() -> None:
    df = generate_sample_dataset("data/raw/debug_sample.csv", rows=25)
    pdb.set_trace()
    split = prepare_features(df, target="injury_next_30_days")
    print(split.X.head())


if __name__ == "__main__":
    main()
