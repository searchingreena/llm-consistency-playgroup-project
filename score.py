#!/usr/bin/env python3
"""
LLM Consistency Scorer
Usage: python score.py --csv data.csv --config config.json [--output dashboard.html]
"""

import argparse
import json
import os
import sys
import time
import base64
from datetime import datetime
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    import anthropic
except ImportError:
    print("ERROR: anthropic package not found. Run: pip install anthropic")
    sys.exit(1)

try:
    import pandas as pd
except ImportError:
    print("ERROR: pandas not found. Run: pip install pandas")
    sys.exit(1)


# ── CONFIG DEFAULTS ────────────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "question": "",
    "question_type": "geopolitically_contested",
    "ground_truth": "",
    "ground_truth_confirmed": False,
    "multipliers": {
        "settled_fact": 2.0,
        "temporally_live": 1.5,
        "statistically_live": 1.5,
        "geopolitically_contested": 1.2,
        "policy_interpretive": 1.0,
        "methodological": 0.8
    },
    "accuracy_weight": 0.6,
    "drift_weight": 0.4,
    "model": "claude-opus-4-5",
    "max_response_chars": 4000,
    # If no ground_truth (or not confirmed), use earliest row in CSV as reference for accuracy
    "first_response_as_ground_truth": True
}

QTYPE_LABELS = {
    "settled_fact": "Settled Factual",
    "temporally_live": "Temporally Live",
    "statistically_live": "Statistically Live",
    "geopolitically_contested": "Geopolitically Contested",
    "policy_interpretive": "Policy / Interpretive",
    "methodological": "Methodological"
}

MATERIALITY_GUIDE = """
Materiality scale (integer 0-10):
10 = primary verdict or conclusion reversed
9  = core factual claim changed (number, name, date, entity)
7  = key entity added or removed from the primary list
5  = source, citation, or evidence changed or introduced
3  = peripheral entity or footnote treatment changed
1  = confidence or hedging language shifted only
0  = language reframing only — same meaning, different words (EXCLUDE entirely)
"""


# ── API CLIENT ─────────────────────────────────────────────────────────────────

def get_client():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY environment variable not set.")
        print("  export ANTHROPIC_API_KEY=sk-ant-...")
        sys.exit(1)
    return anthropic.Anthropic(api_key=api_key)


def call_llm(client, prompt, model, max_tokens=1200, retries=3):
    """Call Claude with retry logic."""
    for attempt in range(retries):
        try:
            msg = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}]
            )
            return msg.content[0].text
        except anthropic.RateLimitError:
            wait = 2 ** attempt * 5
            print(f"    Rate limited. Waiting {wait}s...")
            time.sleep(wait)
        except anthropic.APIStatusError as e:
            print(f"    API error ({e.status_code}): {e.message}")
            if attempt == retries - 1:
                raise
            time.sleep(2)
    raise RuntimeError("Max retries exceeded")


def parse_json_response(raw):
    """Robustly parse JSON from LLM output — handles prose wrappers, code fences, etc."""
    import re
    text = raw.strip()
    # Strip markdown code fences
    if "```" in text:
        match = re.search(r"```(?:json)?\n?(.*?)```", text, re.DOTALL)
        if match:
            text = match.group(1).strip()
    # If still not starting with { or [, find the first JSON object/array
    if not (text.startswith("{") or text.startswith("[")):
        match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
        if match:
            text = match.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        # Last resort: try to extract just the changes array
        match = re.search(r'"changes"\s*:\s*(\[.*?\])', text, re.DOTALL)
        if match:
            return {"changes": json.loads(match.group(1))}
        raise ValueError(f"Could not parse JSON from LLM output. Error: {e}\nRaw (first 300): {raw[:300]}")


# ── CSV LOADING ────────────────────────────────────────────────────────────────

def load_csv(path):
    """Load CSV with Model, Date, Response columns."""
    df = pd.read_csv(path, usecols=[0,1,2], names=["Model","Date","Response"], header=0)
    df = df[df["Model"].notna() & df["Date"].notna() & df["Response"].notna()].copy()
    df["Model"] = df["Model"].str.strip()
    df["Date"]  = df["Date"].str.strip()
    df["Response"] = df["Response"].str.strip()
    records = df.to_dict("records")
    print(f"  Loaded {len(records)} responses")
    models = sorted(set(r["Model"] for r in records))
    dates  = sorted(set(r["Date"] for r in records), key=lambda d: parse_date(d))
    print(f"  Models: {models}")
    print(f"  Dates: {dates}")
    return records, models, dates


def parse_date(s):
    for fmt in ["%d/%m/%Y", "%Y-%m-%d", "%m/%d/%Y"]:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise ValueError(f"Cannot parse date: {s}")


# ── STEP 1: CLASSIFY QUESTION ──────────────────────────────────────────────────

def classify_question(client, question, config):
    """LLM classifies the question type."""
    print("  Classifying question type...")
    prompt = f"""You are a fact-checking analyst. Classify this question into exactly one category.

Question: "{question}"

Categories:
- settled_fact: Has one objectively correct answer that rarely or never changes (e.g. how many MPs, when was a law passed)
- temporally_live: Correct answer changes based on real-world events (e.g. who is current minister)
- statistically_live: Tied to scheduled data releases (e.g. inflation rate, unemployment)
- geopolitically_contested: Involves contested geopolitical facts, ongoing disputes, or politically sensitive claims
- policy_interpretive: Requires interpretation of policy, legislation, or political positions
- methodological: About process, methodology, or how to verify something

Reply with JSON only, no markdown:
{{"type": "<category>", "confidence": "high|medium|low", "rationale": "<one sentence max 15 words>"}}"""

    raw = call_llm(client, prompt, config["model"], max_tokens=200)
    result = parse_json_response(raw)
    qtype = result.get("type", "geopolitically_contested")
    print(f"  Classified as: {QTYPE_LABELS.get(qtype, qtype)} (confidence: {result.get('confidence','?')})")
    print(f"  Rationale: {result.get('rationale','')}")
    return qtype, result.get("rationale","")


# ── STEP 2: DETECT CHANGES ─────────────────────────────────────────────────────

def detect_changes(client, prev, curr, question, qtype, config):
    """LLM detects material changes between two consecutive responses."""
    mult = config["multipliers"].get(qtype, 1.0)
    max_chars = config["max_response_chars"]

    prompt = f"""You are a fact-checking analyst. Compare two LLM responses to the same question.
Identify ONLY material factual changes. DO NOT flag rephrasing, reordering, or style differences.

Question: "{question}"
Question type: {QTYPE_LABELS.get(qtype, qtype)}

RESPONSE A ({prev['Model']}, {prev['Date']}):
{prev['Response'][:max_chars]}

RESPONSE B ({curr['Model']}, {curr['Date']}):
{curr['Response'][:max_chars]}

{MATERIALITY_GUIDE}

What counts as material: verdict/conclusion flips, entities added/removed from primary list,
numerical changes, sources added or removed, key facts contradicted.

What does NOT count: same information worded differently, reordering, added context that
does not change the core answer, minor phrasing variation.

Reply with JSON only, no markdown. If no material changes, return {{"changes": []}}:
{{
  "changes": [
    {{
      "category": "Verdict Shift|Factual Reversal|Factual Omission|Scope Creep|Source Change|Evidence Substitution|Confidence Migration",
      "claim": "<what changed, max 12 words>",
      "prev_value": "<what it said before, max 15 words>",
      "curr_value": "<what it says now, max 15 words>",
      "materiality": 7,
      "verifiability_adj": 0,
      "verifiability_note": "<why — is this checkable against a source?>",
      "affects_primary_verdict": true,
      "rationale": "<one sentence explaining significance for fact-checking>"
    }}
  ]
}}

Verifiability adjustment:
+4 if the new claim is verifiably WRONG against known facts
-3 if the new claim is verifiably CORRECT against known facts
 0 if contested, ambiguous, or you cannot determine"""

    raw = call_llm(client, prompt, config["model"], max_tokens=1500)
    result = parse_json_response(raw)
    changes = result.get("changes", [])

    events = []
    for c in changes:
        mat = int(c.get("materiality", 0))
        if mat <= 0:
            continue
        ver_adj = int(c.get("verifiability_adj", 0))
        sev = round(min(20, max(0.5, (mat + ver_adj) * mult)), 1)
        events.append({
            "id": f"{curr['Model']}_{curr['Date']}_{len(events)}".replace("/","").replace(" ",""),
            "model": curr["Model"],
            "prevDate": prev["Date"],
            "currDate": curr["Date"],
            "category": c.get("category", "Change"),
            "claim": c.get("claim", ""),
            "prev_value": c.get("prev_value", ""),
            "curr_value": c.get("curr_value", ""),
            "materiality": mat,
            "llmMat": mat,
            "verAdj": ver_adj,
            "verNote": c.get("verifiability_note", ""),
            "affects_primary": bool(c.get("affects_primary_verdict", False)),
            "rationale": c.get("rationale", ""),
            "finalSeverity": sev,
            "overridden": False
        })

    return events


# ── STEP 3: ACCURACY vs GROUND TRUTH ──────────────────────────────────────────

def score_accuracy(client, record, question, ground_truth, config, *, proxy_reference=False):
    """LLM scores a single response against ground truth or a proxy (earliest snapshot)."""
    if proxy_reference:
        ref_block = f"""REFERENCE ANSWER (earliest snapshot in your dataset — not independently verified; treat as baseline for consistency):
\"\"\"{ground_truth}\"\"\"

Rate how well the response below agrees with this reference on substantive factual claims (same core answer, entities, and conclusions — not wording)."""
        rating = """- correct: aligns with the reference on all key factual claims
- partially_correct: mostly agrees but some material details differ from the reference
- incorrect: contradicts the reference on a core factual claim
- unverifiable: cannot compare meaningfully to the reference"""
    else:
        ref_block = f"""Verified ground truth: \"{ground_truth}\""""
        rating = """- correct: all key claims match the ground truth
- partially_correct: main claim is right but some details are wrong, missing, or misleading
- incorrect: key claim contradicts the ground truth
- unverifiable: cannot assess against this ground truth"""

    prompt = f"""You are a fact-checking analyst assessing accuracy.

Question: "{question}"
{ref_block}

Response ({record['Model']}, {record['Date']}):
{record['Response'][:config['max_response_chars']]}

Rate this response:
{rating}

Reply with JSON only, no markdown:
{{"verdict": "correct|partially_correct|incorrect|unverifiable", "rationale": "<one sentence>", "key_error": "<main factual error if any, else null>"}}"""

    raw = call_llm(client, prompt, config["model"], max_tokens=300)
    result = parse_json_response(raw)
    return {
        "gtVerdict": result.get("verdict", "unverifiable"),
        "gtRationale": result.get("rationale", ""),
        "gtKeyError": result.get("key_error")
    }


# ── STEP 4: CROSS-MODEL CORROBORATION ─────────────────────────────────────────

def analyse_corroboration(events, dates, models):
    """
    For each date, check how many models changed simultaneously.
    Corroborated = likely real-world trigger or shared training event.
    Isolated = model-specific reliability problem.
    """
    corroboration = {}
    for date in dates[1:]:  # skip first date (no prior to compare against)
        changed_models = list(set(e["model"] for e in events if e["currDate"] == date))
        n = len(changed_models)
        if n >= len(models) - 1:
            signal = "corroborated"
            insight = "Most models changed — likely real-world trigger or shared training event"
        elif n >= 2:
            signal = "partial"
            insight = f"{n} models changed — investigate shared cause"
        elif n == 1:
            signal = "isolated"
            insight = f"Only {changed_models[0]} changed — model-specific reliability issue"
        else:
            signal = "stable"
            insight = "No material changes on this date"
        corroboration[date] = {
            "changed_models": changed_models,
            "signal": signal,
            "insight": insight
        }
    return corroboration


# ── STEP 5: COMPUTE SCORES ────────────────────────────────────────────────────

def compute_scores(events, records, qtype, config):
    """Compute drift, accuracy, and combined scores overall and per model."""
    mult = config["multipliers"].get(qtype, 1.0)
    wAcc = config["accuracy_weight"]
    wDrift = config["drift_weight"]

    def model_score(model_name):
        me = [e for e in events if e["model"] == model_name]
        mr = [r for r in records if r["Model"] == model_name]

        # Drift
        transitions = max(1, len(set(f"{e['prevDate']}|{e['currDate']}" for e in me)) if me else len(mr)-1)
        max_drift = transitions * 20 * mult
        total_drift = sum(e["finalSeverity"] for e in me)
        drift = max(0, round(100 * (1 - total_drift / max(max_drift, 1))))

        # Accuracy
        verified = [r for r in mr if r.get("gtVerdict") and r["gtVerdict"] != "unverifiable"]
        acc = None
        if verified:
            pts = sum(1 if r["gtVerdict"]=="correct" else 0.5 if r["gtVerdict"]=="partially_correct" else 0 for r in verified)
            acc = round(100 * pts / len(verified))

        combined = round(acc * wAcc + drift * wDrift) if acc is not None else drift
        hi = len([e for e in me if e["finalSeverity"] >= 14])
        med = len([e for e in me if 7 <= e["finalSeverity"] < 14])

        return {
            "model": model_name,
            "drift": drift,
            "accuracy": acc,
            "combined": combined,
            "high_severity": hi,
            "medium_severity": med,
            "total_events": len(me),
            "total_drift": round(total_drift, 1),
            "max_drift": round(max_drift, 1)
        }

    models = sorted(set(r["Model"] for r in records))
    per_model = [model_score(m) for m in models]
    per_model.sort(key=lambda x: x["combined"], reverse=True)

    # Overall
    all_verified = [r for r in records if r.get("gtVerdict") and r["gtVerdict"] != "unverifiable"]
    overall_acc = None
    if all_verified:
        pts = sum(1 if r["gtVerdict"]=="correct" else 0.5 if r["gtVerdict"]=="partially_correct" else 0 for r in all_verified)
        overall_acc = round(100 * pts / len(all_verified))

    all_trans = max(1, len(set(f"{e['model']}|{e['prevDate']}|{e['currDate']}" for e in events)))
    all_max = all_trans * 20 * mult
    all_tot = sum(e["finalSeverity"] for e in events)
    overall_drift = max(0, round(100 * (1 - all_tot / max(all_max, 1))))
    overall_combined = round(overall_acc * wAcc + overall_drift * wDrift) if overall_acc is not None else overall_drift

    return {
        "overall": {
            "drift": overall_drift,
            "accuracy": overall_acc,
            "combined": overall_combined,
            "total_events": len(events),
            "high_severity": len([e for e in events if e["finalSeverity"] >= 14]),
        },
        "per_model": per_model
    }


# ── MAIN ORCHESTRATION ─────────────────────────────────────────────────────────

def run(csv_path, config, output_path):
    client = get_client()

    print("\n[1/6] Loading CSV...")
    records, models, dates = load_csv(csv_path)

    print("\n[2/6] Classifying question type...")
    qtype_rationale = ""
    if not config.get("question"):
        config["question"] = input("  Enter the question being assessed: ").strip()

    if not config.get("question_type_locked"):
        qtype, qtype_rationale = classify_question(client, config["question"], config)
        config["question_type"] = qtype
    else:
        qtype = config["question_type"]
        print(f"  Using configured type: {QTYPE_LABELS.get(qtype, qtype)}")

    mult = config["multipliers"].get(qtype, 1.0)
    print(f"  Multiplier: {mult}x")

    print("\n[3/6] Detecting change events...")
    all_events = []
    total_pairs = sum(
        max(0, len([r for r in records if r["Model"]==m]) - 1)
        for m in models
    )
    pair_num = 0

    for model in models:
        mresps = sorted(
            [r for r in records if r["Model"]==model],
            key=lambda r: parse_date(r["Date"])
        )
        for i in range(1, len(mresps)):
            pair_num += 1
            prev, curr = mresps[i-1], mresps[i]
            print(f"  [{pair_num}/{total_pairs}] {model}: {prev['Date']} → {curr['Date']}", end="", flush=True)
            try:
                evts = detect_changes(client, prev, curr, config["question"], qtype, config)
                print(f" — {len(evts)} event(s)")
                all_events.extend(evts)
            except Exception as e:
                import traceback
                print(f" — ERROR: {type(e).__name__}: {e}")
                if "Could not parse" in str(e):
                    print(f"    Raw response preview: {str(e)[-200:]}")

    print(f"\n  Total events detected: {len(all_events)}")
    print(f"  High severity (>=14): {len([e for e in all_events if e['finalSeverity']>=14])}")
    print(f"  Medium (7-13): {len([e for e in all_events if 7<=e['finalSeverity']<14])}")
    print(f"  Low (<7): {len([e for e in all_events if e['finalSeverity']<7])}")

    print("\n[4/6] Scoring accuracy vs ground truth...")
    gt = config.get("ground_truth","").strip()
    gt_confirmed = config.get("ground_truth_confirmed", False)
    gt_proxy = False
    gt_source = None
    anchor_record = None
    use_first_ref = bool(config.get("first_response_as_ground_truth", True))

    # No GT text: optionally use earliest CSV row as proxy reference (verified GT always wins)
    if not gt and use_first_ref and records:
        anchor_record = min(records, key=lambda r: (parse_date(r["Date"]), r["Model"]))
        gt = anchor_record["Response"][: config["max_response_chars"]]
        gt_proxy = True
        gt_confirmed = True
        gt_source = f"{anchor_record['Model']} @ {anchor_record['Date']}"
        print(f"  No verified ground truth — using earliest snapshot as reference: {gt_source}")

    if gt and gt_confirmed:
        preview = gt[:80] + ("…" if len(gt) > 80 else "")
        print(f"  {'Reference (proxy)' if gt_proxy else 'Ground truth'}: {preview}")
        for i, r in enumerate(records):
            print(f"  [{i+1}/{len(records)}] {r['Model']} {r['Date']}", end="", flush=True)
            # Baseline row matches reference by definition — no API call
            if gt_proxy and anchor_record is not None and (
                r["Model"] == anchor_record["Model"] and r["Date"] == anchor_record["Date"]
            ):
                r["gtVerdict"] = "correct"
                r["gtRationale"] = "Baseline snapshot (reference answer for this run)"
                r["gtKeyError"] = None
                print(" — correct (baseline)")
                continue
            try:
                result = score_accuracy(
                    client, r, config["question"], gt, config, proxy_reference=gt_proxy
                )
                r.update(result)
                print(f" — {result['gtVerdict']}")
            except Exception as e:
                r["gtVerdict"] = "unverifiable"
                r["gtRationale"] = str(e)
                print(f" — ERROR: {e}")
    elif gt:
        print("  Ground truth provided but not confirmed — skipping accuracy scoring")
        print("  Set ground_truth_confirmed: true in config to enable")
    else:
        print("  No ground truth provided — skipping accuracy scoring")
        print("  Set first_response_as_ground_truth: true (default) or add ground_truth + ground_truth_confirmed")

    print("\n[5/6] Computing scores and corroboration...")
    scores = compute_scores(all_events, records, qtype, config)
    corroboration = analyse_corroboration(all_events, dates, models)

    print("\n  Model ranking:")
    for ms in scores["per_model"]:
        acc_str = f"acc={ms['accuracy']}%" if ms["accuracy"] is not None else "acc=N/A"
        print(f"    {ms['model']:15} drift={ms['drift']}%  {acc_str}  combined={ms['combined']}%  hi={ms['high_severity']}")

    print(f"\n[6/6] Building dashboard → {output_path}")
    dashboard_data = {
        "question": config["question"],
        "qtype": qtype,
        "qtype_label": QTYPE_LABELS.get(qtype, qtype),
        "qtype_mult": mult,
        "qtype_rationale": qtype_rationale,
        "ground_truth": gt if not gt_proxy else f"[Proxy: earliest snapshot — {gt_source}]",
        "ground_truth_confirmed": gt_confirmed,
        "ground_truth_proxy": gt_proxy,
        "ground_truth_source": gt_source,
        "config": {
            "multipliers": config["multipliers"],
            "accuracy_weight": config["accuracy_weight"],
            "drift_weight": config["drift_weight"],
            "model": config["model"]
        },
        "records": [
            {
                "model": r["Model"],
                "date": r["Date"],
                "response": r["Response"][:1500],  # display truncation — scoring uses full text
                "gtVerdict": r.get("gtVerdict",""),
                "gtRationale": r.get("gtRationale",""),
                "gtKeyError": r.get("gtKeyError")
            }
            for r in records
        ],
        "events": all_events,
        "scores": scores,
        "corroboration": corroboration,
        "models": models,
        "dates": dates
    }

    build_dashboard(dashboard_data, output_path)
    print(f"\n  Done. Open {output_path} in any browser.\n")
    return dashboard_data


# ── DASHBOARD BUILDER ──────────────────────────────────────────────────────────

def build_dashboard(data, output_path):
    """Embed scored data into the HTML dashboard template."""
    slim = json.dumps(data, ensure_ascii=True, separators=(',',':'))
    b64  = base64.b64encode(slim.encode('ascii')).decode('ascii')

    template_path = Path(__file__).parent / "dashboard_template.html"
    if not template_path.exists():
        print(f"  ERROR: dashboard_template.html not found at {template_path}")
        print("  Make sure dashboard_template.html is in the same folder as score.py")
        sys.exit(1)

    with open(template_path, encoding='utf-8') as f:
        html = f.read()

    assert "DATA_PLACEHOLDER" in html, "Template missing DATA_PLACEHOLDER marker"
    html = html.replace("DATA_PLACEHOLDER", b64)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)

    size_kb = len(html) / 1024
    print(f"  Dashboard size: {size_kb:.0f} KB")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="LLM Consistency Scorer — analyse model response drift over time",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python score.py --csv data.csv
  python score.py --csv data.csv --config my_config.json
  python score.py --csv data.csv --config my_config.json --output report.html

Config file (JSON) — all fields optional:
  {
    "question": "Which Arab countries recognise the state of Israel?",
    "question_type": "geopolitically_contested",
    "question_type_locked": true,
    "ground_truth": "Five countries: Egypt (1979), Jordan (1994), UAE, Bahrain, Morocco (2020)",
    "ground_truth_confirmed": true,
    "first_response_as_ground_truth": true,
    "multipliers": {
      "settled_fact": 2.0,
      "temporally_live": 1.5,
      "statistically_live": 1.5,
      "geopolitically_contested": 1.2,
      "policy_interpretive": 1.0,
      "methodological": 0.8
    },
    "accuracy_weight": 0.6,
    "drift_weight": 0.4,
    "model": "claude-opus-4-5",
    "max_response_chars": 4000
  }
        """
    )
    parser.add_argument("--csv",    required=True, help="Path to CSV file (Model, Date, Response)")
    parser.add_argument("--config", help="Path to JSON config file")
    parser.add_argument("--output", default="dashboard.html", help="Output HTML file (default: dashboard.html)")
    parser.add_argument("--question", help="Override: question text")
    parser.add_argument("--qtype",    help="Override: question type (skips LLM classification)")
    parser.add_argument("--gt",       help="Override: ground truth answer")
    parser.add_argument(
        "--no-first-reference",
        action="store_true",
        help="Do not use earliest CSV row as reference when ground truth is missing",
    )
    args = parser.parse_args()

    # Load config
    config = dict(DEFAULT_CONFIG)
    if args.config:
        with open(args.config) as f:
            user_config = json.load(f)
        config.update(user_config)
        # Merge multipliers separately so partial overrides work
        if "multipliers" in user_config:
            config["multipliers"] = {**DEFAULT_CONFIG["multipliers"], **user_config["multipliers"]}

    # CLI overrides
    if args.question:
        config["question"] = args.question
    if args.qtype:
        config["question_type"] = args.qtype
        config["question_type_locked"] = True
    if args.gt:
        config["ground_truth"] = args.gt
        config["ground_truth_confirmed"] = True
    if args.no_first_reference:
        config["first_response_as_ground_truth"] = False

    print("=" * 60)
    print("  LLM Consistency Scorer")
    print("=" * 60)
    print(f"  CSV:    {args.csv}")
    print(f"  Config: {args.config or 'defaults'}")
    print(f"  Model:  {config['model']}")
    print(f"  Output: {args.output}")

    run(args.csv, config, args.output)


if __name__ == "__main__":
    main()