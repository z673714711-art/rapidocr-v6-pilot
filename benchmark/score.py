"""Score a private OCR run against signed region references using the standard library."""

import argparse
from collections import Counter
from datetime import datetime
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median
import unicodedata

STATUSES = ("completed", "empty", "failed", "stopped", "not_run")
MEASURABLE = {"completed", "empty"}
CRITICAL_SYMBOLS = frozenset(".．·⋅̇̄̅+＋-−－×✕÷*/／⁄＝=<>＜＞≤≥≠:：()（）[]［］{}｛｝○〇")


def normalize(text):
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))


def edit_counts(reference, result):
    """Return edit distance and the critical-symbol subset on one optimal alignment."""
    distance = [list(range(len(result) + 1))]
    for i, left in enumerate(reference, 1):
        previous = distance[-1]
        current = [i]
        for j, right in enumerate(result, 1):
            current.append(min(previous[j - 1] + (left != right),
                               previous[j] + 1, current[j - 1] + 1))
        distance.append(current)

    i, j = len(reference), len(result)
    critical = 0
    while i or j:
        if i and j and distance[i][j] == distance[i - 1][j - 1] + (reference[i - 1] != result[j - 1]):
            left, right = reference[i - 1], result[j - 1]
            critical += left != right and (left in CRITICAL_SYMBOLS or right in CRITICAL_SYMBOLS)
            i -= 1
            j -= 1
        elif i and distance[i][j] == distance[i - 1][j] + 1:
            critical += reference[i - 1] in CRITICAL_SYMBOLS
            i -= 1
        else:
            critical += result[j - 1] in CRITICAL_SYMBOLS
            j -= 1
    return distance[-1][-1], critical


def signed(review, source_field):
    stamp = review.get("reviewed_at")
    reviewer = review.get("reviewer")
    if review.get(source_field) != "human" or not isinstance(reviewer, str) or not reviewer.strip():
        return False
    if not isinstance(stamp, str):
        return False
    try:
        return datetime.fromisoformat(stamp).utcoffset() is not None
    except ValueError:
        return False


def index_entries(entries):
    index = {}
    for entry in entries:
        region_id = entry["region_id"]
        if not isinstance(region_id, str) or not region_id or region_id in index:
            raise ValueError(f"invalid or duplicate region ID: {region_id!r}")
        if not isinstance(entry.get("kind"), str) or not entry["kind"]:
            raise ValueError(f"missing kind: {region_id}")
        if not re.fullmatch(r"[0-9a-f]{64}", entry["input_sha256"]):
            raise ValueError(f"invalid SHA-256: {region_id}")
        index[region_id] = entry
    return index


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "rate": numerator / denominator if denominator else None}


def accuracy_counts(samples):
    chars = sum(item["reference_chars"] for item in samples)
    symbols = sum(item["reference_symbols"] for item in samples)
    formulas = [item for item in samples if item["kind"] == "formula"]
    return {
        "cer": ratio(sum(item["edits"] for item in samples), chars),
        "exact_match": ratio(sum(item["exact"] for item in samples), len(samples)),
        "formula_exact_match": ratio(sum(item["exact"] for item in formulas), len(formulas)),
        "critical_symbol_error": ratio(sum(item["critical_edits"] for item in samples), symbols),
    }


def score_run(run, gold):
    dataset = run["dataset_id"]
    if run["schema_version"] != 1 or gold["schema_version"] != 1:
        raise ValueError("unsupported schema version")
    if not isinstance(dataset, str) or not dataset or gold["dataset_id"] != dataset:
        raise ValueError("run and gold dataset IDs differ")
    plan = run["planned_region_ids"]
    rows = index_entries(run["results"])
    if len(set(plan)) != len(plan) or set(plan) != set(rows):
        raise ValueError("results must include exactly one entry for each planned region")
    references = index_entries(gold["annotations"])

    status_counts = dict.fromkeys(STATUSES, 0)
    coverage = Counter()
    completeness = []
    timings = []
    quality = []
    by_region = []
    for region_id in plan:
        row = rows[region_id]
        kind, status = row["kind"], row["status"]
        if status not in status_counts:
            raise ValueError(f"unknown execution status: {region_id}")
        status_counts[status] += 1
        raw_text, timing = row["raw_text"], row.get("inference_ms")
        if status == "completed" and (not isinstance(raw_text, str) or not raw_text.strip()):
            raise ValueError(f"completed output has no text: {region_id}")
        if status == "empty" and raw_text != "":
            raise ValueError(f"empty output must contain an empty string: {region_id}")
        if status not in MEASURABLE and (raw_text is not None or not row.get("failure_reason")):
            raise ValueError(f"non-completed result must include a failure reason and null text: {region_id}")
        if timing is not None:
            if (type(timing) not in (int, float) or not isfinite(timing)
                    or timing < 0 or status == "not_run"):
                raise ValueError(f"invalid inference time: {region_id}")
            timings.append(timing)
        if kind == "question":
            completeness.append(
                row["question_complete"]
                if type(row.get("question_complete")) is bool
                and signed(row.get("completeness_review") or {}, "source")
                else None
            )

        reference = references.get(region_id)
        detail = {"region_id": region_id, "kind": kind, "status": status, "inference_ms": timing}
        by_region.append(detail)
        if reference is not None and (reference["kind"] != kind or reference["input_sha256"] != row["input_sha256"]):
            raise ValueError(f"kind or SHA-256 mismatch: {region_id}")
        if (reference is None or not signed(reference, "review_source")
                or reference.get("text_status") != "confirmed"
                or reference.get("scope_status") != "confirmed"):
            detail["quality_status"] = "unconfirmed_reference"
            continue
        reference_text = reference.get("reference_text")
        if not isinstance(reference_text, str) or not reference_text.strip():
            raise ValueError(f"confirmed reference must contain text: {region_id}")
        coverage["eligible"] += 1
        if status not in MEASURABLE:
            detail["quality_status"] = "engine_unavailable"
            continue
        expected, predicted = normalize(reference_text), normalize(raw_text)
        edits, symbol_edits = edit_counts(expected, predicted)
        detail.update(quality_status="scored", edits=edits, critical_edits=symbol_edits,
                      exact=expected == predicted, reference_chars=len(expected),
                      reference_symbols=sum(c in CRITICAL_SYMBOLS for c in expected))
        quality.append(detail)

    confirmed = [result for result in completeness if result is not None]
    return {
        "schema_version": 1,
        "dataset_id": dataset,
        "run_id": run["run_id"],
        "status_counts": status_counts,
        "coverage": {"planned": len(plan), "eligible": coverage["eligible"], "scored": len(quality),
                     "pending_reference": len(plan) - coverage["eligible"],
                     "eligible_engine_unavailable": coverage["eligible"] - len(quality)},
        **accuracy_counts(quality),
        "by_kind": {kind: accuracy_counts([item for item in quality if item["kind"] == kind])
                    for kind in sorted({row["kind"] for row in rows.values()})},
        "question_completeness": {**ratio(sum(confirmed), len(confirmed)),
                                  "pending": len(completeness) - len(confirmed)},
        "inference_ms": {"count": len(timings), "total": round(sum(timings), 6) if timings else None,
                         "median": median(timings) if timings else None,
                         "scope": run.get("inference_timing_scope")},
        "initialization_ms": run.get("initialization_ms"),
        "peak_working_set_mib": run.get("peak_working_set_mib"),
        "regions": by_region,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        run = json.loads(args.run.read_text(encoding="utf-8-sig"))
        gold = json.loads(args.gold.read_text(encoding="utf-8-sig"))
        report = json.dumps(score_run(run, gold), ensure_ascii=False, indent=2)
        if args.output:
            with args.output.open("x", encoding="utf-8") as output:
                output.write(report + "\n")
        else:
            print(report)
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.exit(2, f"OCR scoring failed: {error}\n")


if __name__ == "__main__":
    main()
