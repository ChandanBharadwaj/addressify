#!/usr/bin/env python3
"""Fine-tune GLiNER on address extraction data from gliner_samples table.

Usage:
    DATABASE_URL=postgresql://postgres:postgres@localhost:5433/address_extractor \
    python scripts/finetune_gliner.py \
        --output-dir models/gliner-finetuned \
        --epochs 3 \
        --batch-size 8 \
        --learning-rate 1e-5

    # Resume from a checkpoint
    python scripts/finetune_gliner.py \
        --base-model models/gliner-finetuned \
        --output-dir models/gliner-finetuned-v2
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from sqlalchemy import text

from address_extractor.db.session import get_session


def load_dataset_from_db(split: str) -> list[dict]:
    """Load GLiNER training samples from the DB for a given split."""
    with get_session() as session:
        rows = session.execute(
            text("SELECT tokenized_text, ner FROM gliner_samples WHERE split = :s"),
            {"s": split},
        ).fetchall()

    samples = []
    for tokenized_text, ner in rows:
        ner_list = ner if isinstance(ner, list) else json.loads(ner)
        samples.append({"tokenized_text": tokenized_text, "ner": ner_list})
    return samples


def main():
    parser = argparse.ArgumentParser(description="Fine-tune GLiNER for address extraction")
    parser.add_argument("--base-model", default="urchade/gliner_multi_pii-v1",
                        help="Base model name or path to fine-tuned checkpoint")
    parser.add_argument("--output-dir", default="models/gliner-finetuned",
                        help="Directory to save fine-tuned model")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--freeze", nargs="*", default=None,
                        help="Components to freeze (e.g. text_encoder)")
    parser.add_argument("--eval-strategy", default="epoch",
                        choices=["epoch", "steps", "no"])
    parser.add_argument("--save-strategy", default="epoch",
                        choices=["epoch", "steps", "no"])
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading training data from DB...")
    train_data = load_dataset_from_db("train")
    val_data = load_dataset_from_db("val")
    print(f"  Train: {len(train_data)} samples")
    print(f"  Val:   {len(val_data)} samples")

    if not train_data:
        print("No training data found. Run prepare_gliner_data.py first.")
        sys.exit(1)
    if not val_data:
        print("Warning: no validation data. Using 10% of train as val.")
        split_at = max(1, int(len(train_data) * 0.9))
        val_data = train_data[split_at:]
        train_data = train_data[:split_at]

    # Load model
    print(f"\nLoading base model: {args.base_model}")
    from gliner import GLiNER
    from gliner.training import TrainingArguments

    model = GLiNER.from_pretrained(args.base_model)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        eval_strategy=args.eval_strategy,
        save_strategy=args.save_strategy,
        logging_steps=50,
        save_total_limit=2,
        load_best_model_at_end=True if args.eval_strategy != "no" else False,
        use_cpu=True,
        dataloader_num_workers=0,
    )

    print(f"\nStarting fine-tuning for {args.epochs} epochs...")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Output: {output_dir}")

    trainer = model.train_model(
        train_dataset=train_data,
        eval_dataset=val_data,
        training_args=training_args,
        freeze_components=args.freeze,
    )

    # Save the final model
    model.save_pretrained(str(output_dir / "final"))
    print(f"\nFine-tuned model saved to: {output_dir / 'final'}")
    print(f"Use it with: --checkpoint-path {output_dir / 'final'}")
    print(f"\nTo use in pipeline, update configs/default.yaml:")
    print(f'  gliner.checkpoint_path: "{output_dir / "final"}"')


if __name__ == "__main__":
    main()
