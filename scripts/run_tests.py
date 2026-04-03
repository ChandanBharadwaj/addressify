#!/usr/bin/env python3
"""
Sample extraction test runner.

Loads test cases from data/test_samples.json, runs each through the
AddressExtractionPipeline, and prints a structured report.

Usage:
    python scripts/run_tests.py
    python scripts/run_tests.py --verbose
    python scripts/run_tests.py --id us_003          # run one case by id
    python scripts/run_tests.py --filter multi,edge  # run matching ids
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from address_extractor.pipeline import AddressExtractionPipeline

SAMPLES_PATH = Path(__file__).parent.parent / "data" / "test_samples.json"

# ANSI colours (disabled on Windows if not supported)
GREEN  = "\033[32m"
RED    = "\033[31m"
YELLOW = "\033[33m"
CYAN   = "\033[36m"
BOLD   = "\033[1m"
RESET  = "\033[0m"


def _color(text: str, code: str) -> str:
    try:
        return f"{code}{text}{RESET}"
    except Exception:
        return text


def run(verbose: bool, id_filter: str | None, tag_filter: list[str]) -> None:
    samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))

    # Apply filters
    if id_filter:
        samples = [s for s in samples if s["id"] == id_filter]
    if tag_filter:
        samples = [s for s in samples if any(t in s["id"] for t in tag_filter)]

    if not samples:
        print("No samples matched the filter.")
        sys.exit(1)

    print(_color(f"\n{'='*65}", BOLD))
    print(_color("  Address Extraction — Sample Test Report", BOLD))
    print(_color(f"{'='*65}\n", BOLD))

    print("Loading pipeline...", end=" ", flush=True)
    t0 = time.perf_counter()
    pipeline = AddressExtractionPipeline()
    print(f"ready ({time.perf_counter() - t0:.1f}s)\n")

    passed = failed = 0
    total_ms = 0.0

    for sample in samples:
        sid         = sample["id"]
        description = sample["description"]
        text        = sample["text"]
        expected    = sample["expected_count"]
        notes       = sample.get("notes", "")

        t_start = time.perf_counter()
        results = pipeline.extract(text)
        elapsed_ms = (time.perf_counter() - t_start) * 1000
        total_ms += elapsed_ms

        found = len(results)
        ok    = found == expected

        status_str = _color("PASS", GREEN) if ok else _color("FAIL", RED)
        print(f"[{status_str}] {_color(sid, CYAN)}  —  {description}")
        print(f"       expected={expected}  found={found}  ({elapsed_ms:.0f} ms)")

        if notes and verbose:
            print(f"       note: {notes}")

        if results and verbose:
            for i, r in enumerate(results, 1):
                c = r.components
                parts = [
                    c.address_line_1,
                    c.address_line_2,
                    c.address_line_3,
                    c.city,
                    c.state,
                    c.postal_code,
                    c.country,
                ]
                addr_str = ", ".join(p for p in parts if p)
                print(f"       [{i}] raw:        {r.raw!r}")
                print(f"           parsed:     {addr_str or '(no components)'}")
                if c.country_code:
                    print(f"           country_code: {c.country_code}")
                print(f"           confidence: {r.confidence:.3f}")

        if not ok and not verbose:
            # Show raw extractions even in non-verbose mode on failure
            for r in results:
                print(f"       -> {r.raw!r}")

        print()

        if ok:
            passed += 1
        else:
            failed += 1

    # Summary
    avg_ms = total_ms / len(samples)
    print(_color(f"{'='*65}", BOLD))
    print(f"  Total: {len(samples)}  |  "
          f"{_color(str(passed) + ' passed', GREEN)}  |  "
          f"{_color(str(failed) + ' failed', RED if failed else GREEN)}  |  "
          f"avg {avg_ms:.0f} ms/doc")
    print(_color(f"{'='*65}\n", BOLD))

    sys.exit(0 if failed == 0 else 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run address extraction on test samples")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Show parsed components for every result")
    parser.add_argument("--id", default=None,
                        help="Run a single test case by its id (e.g. us_003)")
    parser.add_argument("--filter", default=None,
                        help="Comma-separated prefixes to filter cases (e.g. edge,multi)")
    args = parser.parse_args()

    tag_filter = [t.strip() for t in args.filter.split(",")] if args.filter else []
    run(verbose=args.verbose, id_filter=args.id, tag_filter=tag_filter)


if __name__ == "__main__":
    main()
