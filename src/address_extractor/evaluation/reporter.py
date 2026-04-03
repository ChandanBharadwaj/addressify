"""Evaluation reporter: generates human-readable reports and trend analysis.

Reads persisted evaluation data from PostgreSQL and produces:
- JSON summary reports
- HTML trend reports (entity F1 over time, latency trends)
- Error analysis: top failure patterns grouped by country/locale
- Model comparison tables
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from address_extractor.db.models import EvaluationRun


class EvaluationReporter:
    """Reads evaluation data from DB and produces reports."""

    def __init__(self, session: Session):
        self.session = session

    def generate_report(
        self,
        evaluation_run_id: uuid.UUID,
        output_dir: str | Path = "evaluation/reports",
    ) -> dict[str, Any]:
        """Generate a full report for one evaluation run.

        Returns a JSON-serialisable dict and writes files to output_dir.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        eval_run: EvaluationRun | None = self.session.get(EvaluationRun, evaluation_run_id)
        if not eval_run:
            raise ValueError(f"EvaluationRun {evaluation_run_id} not found")

        report: dict[str, Any] = {
            "evaluation_run_id": str(evaluation_run_id),
            "model_version_id": str(eval_run.model_version_id),
            "split": eval_run.split,
            "started_at": eval_run.started_at.isoformat() if eval_run.started_at else None,
            "ended_at": eval_run.ended_at.isoformat() if eval_run.ended_at else None,
            "status": eval_run.status,
            "num_samples": eval_run.num_samples,
            "aggregate_metrics": {
                "entity_f1": eval_run.entity_f1,
                "token_f1": eval_run.token_f1,
                "component_accuracy": eval_run.component_accuracy,
            },
            "latency": {
                "p50_ms": eval_run.latency_p50_ms,
                "p95_ms": eval_run.latency_p95_ms,
                "p99_ms": eval_run.latency_p99_ms,
                "mean_ms": eval_run.latency_mean_ms,
                "throughput_per_sec": eval_run.throughput_samples_per_sec,
            },
            "full_metrics": eval_run.metrics,
        }

        # Error analysis
        report["error_analysis"] = self._error_analysis(eval_run)

        # Trend data
        report["trend"] = self._entity_f1_trend(eval_run.model_version_id, eval_run.split)

        # Write JSON
        json_path = output_path / f"eval_{str(evaluation_run_id)[:8]}.json"
        json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

        # Write HTML
        html_path = output_path / f"eval_{str(evaluation_run_id)[:8]}.html"
        html_path.write_text(self._render_html(report), encoding="utf-8")

        print(f"[Reporter] Report written to {json_path} and {html_path}")
        return report

    def compare_models(self, split: str = "test") -> list[dict]:
        """Query the model_leaderboard view and return comparison data."""
        try:
            rows = self.session.execute(
                text("SELECT * FROM model_leaderboard WHERE split = :split"),
                {"split": split},
            ).fetchall()
            return [dict(row._mapping) for row in rows]
        except Exception as exc:
            print(f"[Reporter] Warning: leaderboard query failed: {exc}")
            return []

    def check_regressions(self) -> list[dict]:
        """Query version_regression_check view for all pending regressions."""
        try:
            rows = self.session.execute(
                text("SELECT * FROM version_regression_check WHERE f1_delta < -0.005")
            ).fetchall()
            return [dict(row._mapping) for row in rows]
        except Exception as exc:
            print(f"[Reporter] Warning: regression check failed: {exc}")
            return []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _error_analysis(self, eval_run: EvaluationRun) -> dict:
        """Summarize span detection errors from aggregated eval run metrics."""
        metrics = eval_run.metrics or {}
        n = eval_run.num_samples or 0
        if not n:
            return {}
        return {
            "total_samples": n,
            "entity_f1": eval_run.entity_f1,
            "eval_precision": metrics.get("eval_precision"),
            "eval_recall": metrics.get("eval_recall"),
            "eval_token_f1": metrics.get("eval_token_f1"),
            "per_label": metrics.get("eval_per_label", {}),
        }

    def _entity_f1_trend(self, model_version_id: uuid.UUID, split: str) -> list[dict]:
        """Return entity F1 over time for the given model+split."""
        runs = (
            self.session.query(EvaluationRun)
            .filter(
                EvaluationRun.model_version_id == model_version_id,
                EvaluationRun.split == split,
                EvaluationRun.status == "completed",
            )
            .order_by(EvaluationRun.started_at)
            .all()
        )
        return [
            {
                "started_at": r.started_at.isoformat() if r.started_at else None,
                "entity_f1": r.entity_f1,
                "component_accuracy": r.component_accuracy,
                "latency_p95_ms": r.latency_p95_ms,
                "num_samples": r.num_samples,
            }
            for r in runs
        ]

    def _render_html(self, report: dict) -> str:
        """Produce a minimal HTML report page."""
        metrics = report.get("aggregate_metrics", {})
        latency = report.get("latency", {})
        trend = report.get("trend", [])

        trend_rows = "".join(
            f"<tr><td>{t.get('started_at','')[:10]}</td>"
            f"<td>{t.get('entity_f1','')}</td>"
            f"<td>{t.get('latency_p95_ms','')}</td></tr>"
            for t in trend
        )

        return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><title>Evaluation Report</title>
<style>
  body {{ font-family: sans-serif; max-width: 900px; margin: 2rem auto; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th, td {{ border: 1px solid #ccc; padding: 0.5rem 1rem; text-align: left; }}
  th {{ background: #f0f0f0; }}
  .good {{ color: green; }} .bad {{ color: red; }}
</style>
</head>
<body>
<h1>Evaluation Report</h1>
<p><strong>Run ID:</strong> {report.get('evaluation_run_id')}</p>
<p><strong>Split:</strong> {report.get('split')} &nbsp;
   <strong>Status:</strong> {report.get('status')} &nbsp;
   <strong>Samples:</strong> {report.get('num_samples')}</p>

<h2>Aggregate Metrics</h2>
<table>
  <tr><th>Metric</th><th>Value</th></tr>
  <tr><td>Entity F1</td><td>{metrics.get('entity_f1', 'N/A')}</td></tr>
  <tr><td>Token F1</td><td>{metrics.get('token_f1', 'N/A')}</td></tr>
  <tr><td>Component Accuracy</td><td>{metrics.get('component_accuracy', 'N/A')}</td></tr>
</table>

<h2>Latency (CPU)</h2>
<table>
  <tr><th>Metric</th><th>Value (ms)</th></tr>
  <tr><td>P50</td><td>{latency.get('p50_ms', 'N/A')}</td></tr>
  <tr><td>P95</td><td>{latency.get('p95_ms', 'N/A')}</td></tr>
  <tr><td>P99</td><td>{latency.get('p99_ms', 'N/A')}</td></tr>
  <tr><td>Mean</td><td>{latency.get('mean_ms', 'N/A')}</td></tr>
  <tr><td>Throughput</td><td>{latency.get('throughput_per_sec', 'N/A')} samples/sec</td></tr>
</table>

<h2>Entity F1 Trend</h2>
<table>
  <tr><th>Date</th><th>Entity F1</th><th>P95 Latency (ms)</th></tr>
  {trend_rows}
</table>

<h2>Full Metrics (JSON)</h2>
<pre>{json.dumps(report.get('full_metrics', {}), indent=2)}</pre>
</body>
</html>"""
