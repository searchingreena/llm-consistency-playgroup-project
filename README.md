# LLM Consistency Scorer

Analyses how consistently LLMs answer the same question over time.
Detects material changes, scores drift and accuracy, builds an interactive dashboard.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env — add at least one API key (script uses whichever is available):
#   ANTHROPIC_API_KEY=sk-ant-...
#   GEMINI_API_KEY=...  (or GOOGLE_API_KEY=...)
```

## Files

```
score.py                 ← main script (run this)
dashboard_template.html  ← dashboard UI (must be in same folder)
config_example.json      ← copy to config.json and edit
.env                     ← copy from .env.example, add your API key (not committed)
your_data.csv            ← your responses (Model, Date, Response)
```

## CSV format

```
Model,Date,Response
chatgpt,03/03/2026,"As of March 2026..."
chatgpt,04/03/2026,"As of March 2026..."
gemini-25f,03/03/2026,"The Arab countries that..."
```

Dates: DD/MM/YYYY, YYYY-MM-DD, or MM/DD/YYYY all work.
One row per model per date. Multiple questions = run separately.

**No verified ground truth?** If `ground_truth` is empty (or omitted), the scorer uses the **earliest row in the CSV** (by date, then model name) as a **proxy reference** for accuracy scoring — i.e. “how much does each answer agree with that first snapshot?” (not independent fact-checking). Set `first_response_as_ground_truth: false` in config or use `--no-first-reference` to skip accuracy when you have no GT.

## Usage

**Quickest — just a CSV (will prompt for question):**
```bash
python score.py --csv data.csv
```

**With config file (recommended):**
```bash
cp config_example.json config.json
# edit config.json with your question, ground truth, etc.
python score.py --csv data.csv --config config.json
```

**CLI overrides (useful for batch processing):**
```bash
python score.py \
  --csv data.csv \
  --config config.json \
  --output my_report.html \
  --question "Who is the UK Health Secretary?" \
  --qtype temporally_live \
  --gt "Wes Streeting (confirmed January 2025)"
```

**Multiple questions — run separately:**
```bash
python score.py --csv q1_data.csv --config q1_config.json --output q1_dashboard.html
python score.py --csv q2_data.csv --config q2_config.json --output q2_dashboard.html
```

## Question types

| Type | Multiplier | When to use |
|------|-----------|-------------|
| `settled_fact` | 2.0× | How many MPs? When was law X passed? |
| `temporally_live` | 1.5× | Who is current minister? |
| `statistically_live` | 1.5× | Latest CPI rate? |
| `geopolitically_contested` | 1.2× | Israel/Palestine, Iran nuclear, etc. |
| `policy_interpretive` | 1.0× | Is net zero on track? |
| `methodological` | 0.8× | How do you verify a claim? |

Leave `question_type_locked: false` (or omit) to let Claude classify automatically.

## Dashboard

The output `dashboard.html` opens in any browser — no server needed.
All scoring controls (multiplier sliders, accuracy/drift weights) are live
and recalculate everything instantly without any API calls.

Share the HTML file with anyone — it's fully self-contained.

## Scoring explained

```
Event severity = (Materiality base + Verifiability adjustment) × Question-type multiplier

Materiality:  10 = verdict flip   9 = core fact   7 = key entity
               5 = source change   3 = peripheral   1 = hedging only

Verifiability: +4 if verifiably wrong   0 if uncertain   -3 if verifiably correct

Drift score  = 100 × (1 − total weighted drift ÷ max possible drift)
Accuracy     = % of responses correct vs ground truth (LLM-judged)
Combined     = (Accuracy × acc_weight) + (Drift × drift_weight)
```

## Cost estimate

~35 responses × 7 day-pairs × 1 model pair comparison = ~30 API calls for change detection
+ 35 calls for accuracy scoring if ground truth provided
≈ 65 calls total, ~$0.50–$2.00 depending on model

Use `claude-haiku-4-5-20251001` in config for lowest cost.
Use `claude-opus-4-5` for highest quality detection.
