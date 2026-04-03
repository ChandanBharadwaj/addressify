"""EvaluationFramework: runs evaluation jobs and persists results to PostgreSQL."""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone

from sqlalchemy import text
from sqlalchemy.orm import Session
from tqdm import tqdm

from address_extractor.db.models import EvaluationRun, GlinerSample, RunStatus
from address_extractor.evaluation.metrics import (
    compute_component_metrics,
    compute_latency_stats,
    compute_span_metrics,
)

REGRESSION_F1_THRESHOLD = 0.005


class EvaluationFramework:
    """Orchestrates evaluation runs and persists results to the database."""

    def __init__(self, session: Session, model_version_id: uuid.UUID):
        self.session = session
        self.model_version_id = model_version_id

    def run_eval(
        self,
        detector,
        dataset_version_id: uuid.UUID | None = None,
        split: str = "test",
        training_run_id: uuid.UUID | None = None,
        store_predictions: bool = False,
        locale_filter: str | None = None,
        country_filter: str | None = None,
    ) -> EvaluationRun:
        """Evaluate GLiNER span detection against gliner_samples."""
        eval_run = EvaluationRun(
            model_version_id=self.model_version_id,
            training_run_id=training_run_id,
            dataset_version_id=dataset_version_id,
            split=split,
            locale_filter=locale_filter,
            country_filter=country_filter,
            status="running",
            config={"device": "cpu"},
        )
        self.session.add(eval_run)
        self.session.flush()

        try:
            samples = self._fetch_samples(split, locale_filter, country_filter)
            all_preds: list[list[str]] = []
            all_refs: list[list[str]] = []
            inference_times: list[float] = []

            for sample in tqdm(samples, desc=f"Eval [{split}]", unit="sample"):
                t0 = time.perf_counter()
                spans = detector.detect(sample.raw_text)
                elapsed_ms = (time.perf_counter() - t0) * 1000

                tokens = list(sample.tokenized_text)
                pred_bio = _spans_to_bio(spans, tokens, sample.raw_text)
                ref_bio  = _ner_to_bio(sample.ner, tokens)

                all_preds.append(pred_bio)
                all_refs.append(ref_bio)
                inference_times.append(elapsed_ms)

            metrics = compute_span_metrics(all_preds, all_refs)
            latency = compute_latency_stats(inference_times)

            eval_run.status              = "completed"
            eval_run.ended_at            = datetime.now(timezone.utc)
            eval_run.entity_f1           = metrics.get("eval_f1")
            eval_run.metrics             = {**metrics, **latency}
            eval_run.latency_p50_ms      = latency.get("p50_ms")
            eval_run.latency_p95_ms      = latency.get("p95_ms")
            eval_run.latency_p99_ms      = latency.get("p99_ms")
            eval_run.latency_mean_ms     = latency.get("mean_ms")
            eval_run.throughput_samples_per_sec = latency.get("throughput_per_sec")
            eval_run.num_samples         = len(samples)
            self.session.commit()

            self._check_regression(eval_run)
            return eval_run

        except Exception:
            eval_run.status = "failed"
            self.session.commit()
            raise

    def _fetch_samples(
        self, split: str, locale_filter: str | None, country_filter: str | None
    ) -> list[GlinerSample]:
        q = self.session.query(GlinerSample).filter(GlinerSample.split == split)
        if locale_filter:
            q = q.filter(GlinerSample.locale == locale_filter)
        if country_filter:
            q = q.filter(GlinerSample.country_code == country_filter)
        return q.all()

    def _check_regression(self, eval_run: EvaluationRun) -> None:
        try:
            rows = self.session.execute(
                text(
                    "SELECT f1_delta, version_tag FROM version_regression_check "
                    "WHERE version_tag = (SELECT version_tag FROM model_versions WHERE id = :mvid)"
                ),
                {"mvid": str(self.model_version_id)},
            ).fetchall()
            for row in rows:
                delta = row[0]
                if delta is not None and delta < -REGRESSION_F1_THRESHOLD:
                    print(
                        f"\n[REGRESSION ALERT] Model {row[1]}: entity F1 dropped "
                        f"{delta:.4f} vs previous eval on {eval_run.split} split.\n"
                    )
        except Exception:
            pass


def _ner_to_bio(ner: list, tokens: list[str]) -> list[str]:
    """Convert GLiNER NER annotations [[start, end, label], ...] to BIO tags."""
    bio = ["O"] * len(tokens)
    for span in ner:
        s, e = int(span[0]), int(span[1])
        for i in range(s, min(e + 1, len(tokens))):
            bio[i] = "B-ADDR" if i == s else "I-ADDR"
    return bio


def _spans_to_bio(spans, tokens: list[str], raw_text: str) -> list[str]:
    """Convert detected AddressSpan objects to word-level BIO tags."""
    bio = ["O"] * len(tokens)
    char_to_tok: dict[int, int] = {}
    pos = 0
    for i, tok in enumerate(tokens):
        idx = raw_text.find(tok, pos)
        if idx == -1:
            continue
        for c in range(idx, idx + len(tok)):
            char_to_tok[c] = i
        pos = idx + len(tok)
    for span in spans:
        start_char = span.start if hasattr(span, "start") else span.get("start", 0)
        end_char   = span.end   if hasattr(span, "end")   else span.get("end", 0)
        first = True
        for c in range(start_char, end_char):
            tok_idx = char_to_tok.get(c)
            if tok_idx is not None:
                if first:
                    bio[tok_idx] = "B-ADDR"
                    first = False
                elif bio[tok_idx] == "O":
                    bio[tok_idx] = "I-ADDR"
    return bio
