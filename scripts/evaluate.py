#!/usr/bin/env python3
"""Run evaluation against a GLiNER model version and persist results to PostgreSQL.

Usage:
    DATABASE_URL=postgresql://user:pass@localhost/address_extractor \
    python scripts/evaluate.py \
        --model-version-id <uuid> \
        --split test

    # Check for regressions across all models:
    python scripts/evaluate.py --check-regressions
"""
import argparse
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from address_extractor.db.session import get_session
from address_extractor.evaluation.evaluator import EvaluationFramework
from address_extractor.evaluation.reporter import EvaluationReporter
from address_extractor.gliner.model import GLiNERExtractor, GLiNERParserAdapter, GLiNERSpanAdapter
from address_extractor.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Evaluate GLiNER address extraction model")
    parser.add_argument("--model-version-id", help="UUID of the ModelVersion")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--store-predictions", action="store_true",
                        help="Write per-sample predictions to DB")
    parser.add_argument("--generate-report", action="store_true",
                        help="Generate HTML + JSON reports")
    parser.add_argument("--output-dir", default="evaluation/reports")
    parser.add_argument("--locale-filter", default=None)
    parser.add_argument("--country-filter", default=None)
    parser.add_argument("--check-regressions", action="store_true",
                        help="Print regression alerts for all models")
    args = parser.parse_args()

    cfg = load_config(args.config)

    with get_session() as session:
        reporter = EvaluationReporter(session)

        if args.check_regressions:
            regressions = reporter.check_regressions()
            if regressions:
                print(f"\n{len(regressions)} regressions detected:")
                for r in regressions:
                    print(f"  {r}")
            else:
                print("No regressions detected.")
            if not args.model_version_id:
                return

        if not args.model_version_id:
            parser.error("--model-version-id is required unless using --check-regressions only")

        model_version_id = uuid.UUID(args.model_version_id)
        extractor = GLiNERExtractor(cfg.gliner)
        detector = GLiNERSpanAdapter(extractor)
        parser_model = GLiNERParserAdapter(extractor)
        print(f"Using GLiNER: {cfg.gliner.model_name}")

        framework = EvaluationFramework(session, model_version_id)

        print(f"\nRunning evaluation on '{args.split}' split...")
        eval_run = framework.run_eval(
            detector=detector,
            split=args.split,
            store_predictions=args.store_predictions,
            locale_filter=args.locale_filter,
            country_filter=args.country_filter,
        )
        print(f"  Entity F1:   {eval_run.entity_f1}")
        print(f"  Token F1:    {eval_run.token_f1}")
        print(f"  P95 latency: {eval_run.latency_p95_ms} ms")
        print(f"  Samples:     {eval_run.num_samples}")

        if args.generate_report:
            reporter.generate_report(eval_run.id, output_dir=args.output_dir)
            print(f"\nReport written to {args.output_dir}/")

        print("\n--- Model Leaderboard (test split) ---")
        for row in reporter.compare_models(split="test"):
            print(f"  {row.get('model_name')}/{row.get('version_tag')}"
                  f"  entity_f1={row.get('entity_f1')}  p95={row.get('latency_p95_ms')}ms")


if __name__ == "__main__":
    main()
