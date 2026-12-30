"""Recreate the analysis inputs from the original, verified CC v1 audio."""
import argparse
from pathlib import Path

from fetch import TARGET
from src.audio import extract, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=TARGET, help="folder containing COPD and Healthy")
    parser.add_argument("--out", type=Path, default=Path("inputs"))
    args = parser.parse_args()
    d, g = extract(args.root)
    audit = summarize(d)
    args.out.mkdir(exist_ok=True, parents=True)
    g.to_csv(args.out / "folder_features.csv", index=False, float_format="%.10g")
    audit.to_csv(args.out / "recording_audit.csv", index=False, float_format="%.8f")
    print(audit.to_string(index=False))
    print(f"Verified original file manifest. Saved {len(g)} folder rows.")


if __name__ == "__main__":
    main()
