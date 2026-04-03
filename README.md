# Address Extractor

A CPU-only address extraction system that finds and parses postal addresses from unstructured text. Built on [GLiNER](https://github.com/urchade/GLiNER) (`urchade/gliner_multi_pii-v1`) — a single multilingual NER model that replaces traditional two-stage pipelines.

---

## How It Works

```
Raw text
   │
   ▼
TextPreprocessingPipeline      — unicode normalisation, encoding fixes
   │
   ▼
SmartChunker                   — paragraph-first, 300-word sliding window
   │
   ▼
GLiNER  Pass 1: span detection — finds address spans in each chunk
   │
   ▼
GLiNER  Pass 2: component parsing — extracts fields from each span
   │
   ▼
ExtractedAddress(raw, start, end, confidence, components)
```

**Output fields** per address:

| Field | Example |
|---|---|
| `address_line_1` | `350 Fifth Avenue` |
| `address_line_2` | `Suite 4210` |
| `address_line_3` | `Rockefeller Center` |
| `city` | `New York` |
| `state` | `NY` |
| `postal_code` | `10118` |
| `country` | `United States` |
| `country_code` | `US` |

---

## Requirements

- Python 3.10+
- PostgreSQL 14+ (localhost:5433 by default)
- No GPU required — runs fully on CPU

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Database Setup

Set your database URL:

```bash
export DATABASE_URL=postgresql://postgres:postgres@localhost:5433/address_extractor
```

Create the schema:

```bash
python scripts/init_db.py
```

Other DB operations:

```bash
python scripts/init_db.py --drop             # drop everything
python scripts/init_db.py --drop --init      # full reset
python scripts/init_db.py --clear-training   # truncate training data only
python scripts/init_db.py --clear-gliner     # truncate gliner_samples only
```

---

## Quick Start

```python
from address_extractor.pipeline import AddressExtractionPipeline

pipeline = AddressExtractionPipeline()

text = """
Please ship the order to:
    350 Fifth Avenue, Suite 4210
    New York, NY 10118
    United States
"""

results = pipeline.extract(text)

for addr in results:
    print(addr.raw)
    print(addr.components.address_line_1)   # "350 Fifth Avenue"
    print(addr.components.address_line_2)   # "Suite 4210"
    print(addr.components.city)             # "New York"
    print(addr.components.postal_code)      # "10118"
    print(addr.components.country_code)     # "US"
```

Batch extraction:

```python
docs = [doc1, doc2, doc3]
all_results = pipeline.extract_batch(docs)
```

---

## Running the Sample Tests

Test cases live in `data/test_samples.json` (20 real-world examples across 9 countries).

```bash
# Run all tests
python scripts/run_tests.py

# Verbose output — shows parsed components
python scripts/run_tests.py --verbose

# Run a single test case
python scripts/run_tests.py --id us_003

# Filter by prefix (e.g. all edge cases, all UK cases)
python scripts/run_tests.py --filter edge
python scripts/run_tests.py --filter uk,de,fr
```

---

## Configuration

`configs/default.yaml`:

```yaml
gliner:
  model_name: "urchade/gliner_multi_pii-v1"
  checkpoint_path: null                 # set after fine-tuning
  span_threshold: 0.15                  # minimum confidence to keep a detected span
  component_threshold: 0.05             # minimum confidence for component labels
  max_words_per_chunk: 300              # SmartChunker word limit
  overlap_words: 50                     # overlap between chunks
```

---

## Fine-Tuning

### 1. Load training data

The repo ships with 96 seed examples in `data/sample_training_data.jsonl`:

```bash
python scripts/prepare_gliner_data.py           # load default seed data
python scripts/prepare_gliner_data.py --clear   # clear DB then reload
python scripts/prepare_gliner_data.py --file path/to/your_data.jsonl
```

JSONL format (one record per line):

```json
{
  "raw_text": "Ship to 123 Main St, Springfield, IL 62701.",
  "tokenized_text": ["Ship", "to", "123", "Main", "St,", "Springfield,", "IL", "62701."],
  "ner": [[2, 7, "address"]],
  "split": "train",
  "source": "synthetic",
  "locale": "en_US",
  "country_code": "US",
  "language_code": "en",
  "lineage": {}
}
```

### 2. Fine-tune

```bash
DATABASE_URL=postgresql://postgres:postgres@localhost:5433/address_extractor \
python scripts/finetune_gliner.py \
    --output-dir models/gliner-finetuned \
    --epochs 3 \
    --batch-size 8 \
    --learning-rate 1e-5
```

### 3. Activate the checkpoint

In `configs/default.yaml`:

```yaml
gliner:
  checkpoint_path: "models/gliner-finetuned/final"
```

---

## Project Structure

```
address-extractor/
├── configs/
│   └── default.yaml                  # model & inference config
├── data/
│   ├── context_templates.txt         # sentence templates for data generation
│   ├── sample_training_data.jsonl    # 96 seed training examples
│   └── test_samples.json             # 20 real-world test cases
├── models/
│   └── gliner-finetuned/             # fine-tuned checkpoint (after training)
├── scripts/
│   ├── init_db.py                    # create / drop / clear DB schema
│   ├── prepare_gliner_data.py        # load JSONL training data into DB
│   ├── finetune_gliner.py            # fine-tune GLiNER on gliner_samples
│   ├── evaluate.py                   # run evaluation and store metrics
│   ├── run_tests.py                  # run sample test cases
│   └── sql/
│       ├── 01_schema_init.sql        # idempotent schema creation
│       ├── 02_schema_drop.sql        # drop all tables and types
│       ├── 03_clear_training_data.sql
│       └── 04_clear_gliner_data.sql
├── src/address_extractor/
│   ├── pipeline.py                   # main entry point
│   ├── gliner/
│   │   ├── model.py                  # GLiNERExtractor (detect + parse)
│   │   └── labels.py                 # entity labels and component assembly
│   ├── preprocessing/
│   │   ├── pipeline.py               # text cleaning
│   │   └── chunker.py                # SmartChunker + deduplicate_spans
│   ├── data/
│   │   ├── schemas.py                # Pydantic models (ExtractedAddress, etc.)
│   │   └── gliner_loader.py          # JSONL loader for training data
│   ├── db/
│   │   ├── models.py                 # SQLAlchemy ORM
│   │   ├── session.py                # get_session() context manager
│   │   └── schema_init.py            # gliner_samples table helpers
│   └── utils/
│       └── config.py                 # SystemConfig, load_config()
└── requirements.txt
```

---

## Supported Languages

The base model (`urchade/gliner_multi_pii-v1`) supports multilingual extraction out of the box:

| Language | Script | Example country |
|---|---|---|
| English | Latin | US, UK, AU, CA |
| German | Latin | DE, AT, CH |
| French | Latin | FR, BE, CH |
| Spanish | Latin | ES, MX, CO |
| Portuguese | Latin | BR, PT |
| Italian | Latin | IT |
| Dutch | Latin | NL, BE |
| Japanese | Latin (romaji) | JP |
| Chinese | Latin (pinyin) | CN |

Fine-tuning on your own labelled data will improve accuracy for specific locales.

---

## Database Schema

```
gliner_samples      — fine-tuning training data
dataset_versions    — versioned dataset snapshots
model_versions      — model registry
training_runs       — training job records
epoch_metrics       — per-epoch loss / F1
evaluation_runs     — evaluation results
```

Views: `model_leaderboard`, `version_regression_check`
