#!/usr/bin/env python3
"""Retry one existing API result's review registration, without a GPU or inference."""
import argparse
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from defectops.review_registration import ReviewRegistration


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument('--inspection-id')
    commands.add_argument('--preview', action='store_true', help='List IDs and status only, without registration')
    parser.add_argument('--output-root', type=Path, default=ROOT/'artifacts/inspections')
    parser.add_argument('--review-db', type=Path, default=ROOT/'artifacts/review/reviews.sqlite3')
    args = parser.parse_args(argv)
    registration = ReviewRegistration(args.output_root, args.review_db)
    if not args.review_db.is_file():
        parser.error("Registration retry requires an existing review database")
    try:
        registration.initialize()
        if args.preview:
            print(json.dumps(list(registration.scan()), indent=2))
            return 0
        result = registration.inspect(args.inspection_id, register=True)
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(f"Registration unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['status'] == 'REGISTERED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
