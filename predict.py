"""Run a single example or score a CSV without starting a web server."""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.data import REPORTS, ROOT, Customer
from src.scoring import csv_for_export, load_bundle, score_one, score_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--json", type=Path, help="A single customer JSON file")
    choice.add_argument("--csv", type=Path, help="A customer table")
    parser.add_argument("--output", type=Path, default=REPORTS / "scored.csv")
    args = parser.parse_args()
    try:
        bundle = load_bundle()
        if args.csv:
            if args.output.resolve() == args.csv.resolve():
                parser.error("Choose an output file different from the input file.")
            raw = pd.read_csv(args.csv, dtype={"customerID": "string"}, keep_default_na=False)
            scored = score_table(bundle, raw)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(csv_for_export(scored), encoding="utf-8")
            print(f"Scored {len(scored)} rows. Saved {args.output}")
        else:
            path = args.json or ROOT / "examples" / "customer.json"
            customer = Customer.model_validate_json(path.read_text(encoding="utf-8"))
            print(json.dumps(score_one(bundle, customer), indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
