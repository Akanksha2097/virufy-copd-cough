"""Reproduce all held-out scores and figures, offline."""
import argparse
from pathlib import Path

import pandas as pd

from src.study import inventory, predictions, stability, summarize
from src.plots import draw_auc, draw_inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    g = pd.read_csv(args.inputs / "folder_features.csv")
    held = predictions(g)
    pooled, folds, contrasts = summarize(held)
    tables = dict(predictions=held, metrics=pooled, fold_metrics=folds,
                  auc_differences=contrasts, folder_audit=inventory(g), split_stability=stability(g))
    for name, frame in tables.items():
        frame.to_csv(args.out / f"{name}.csv", index=False, float_format="%.12g")
    draw_auc(pooled, args.out / "auc.png")
    draw_inventory(g, args.out / "inventory.png")
    print(pooled.round(3).to_string(index=False))
    print(contrasts.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
