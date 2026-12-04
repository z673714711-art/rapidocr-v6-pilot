"""Aggregate frozen engineering results without scoring reference drafts."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from benchmark.execute_v2 import BUNDLE, ROOT, inputs_for, load, save, sha


def summarize(directory):
    metrics = load(directory / "metrics.json")
    results = directory / "results.jsonl"
    rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()] if results.exists() else []
    times = [row["inference_ms"] for row in rows if row.get("inference_ms") is not None]
    meta_path = directory / "engine.json"
    meta = load(meta_path) if meta_path.exists() else {}
    return {
        "engine":metrics["engine"], "scope":metrics["scope"], "mode":metrics["mode"],
        "attempt_directory":directory.parent.name, "status":metrics["status"], "counts":metrics["counts"],
        "resource_stop":metrics["guard_reason"], "versions":meta.get("versions"), "models":meta.get("models"),
        "settings":meta.get("settings"), "initialization_seconds":meta.get("initialization_seconds"),
        "inference_total_seconds":sum(times)/1000 if times else None, "median_ms":median(times) if times else None,
        "wss_peak_mib":metrics["working_set_peak_sampled_mib"], "min_available_mib":metrics["minimum_system_available_mib"],
        "peak_cpu_percent":metrics["process_cpu_percent_peak_sampled"], "avg_cpu_percent":metrics["process_cpu_average_sampled"],
    }


def summarize_gguf(path):
    metrics=load(path)
    times=[row["wall_seconds"] for row in metrics["requests"] if row.get("wall_seconds") is not None]
    stats=metrics.get("monitoring") or {}
    return {
        "engine":"gguf", "scope":"pages", "mode":path.parent.parent.name, "status":metrics["status"],
        "counts":dict(Counter(row["status"] for row in metrics["requests"])),
        "resource_stop":metrics.get("memory_guard_triggered"), "models_revision":metrics["models"]["commit"],
        "initialization_seconds":metrics.get("model_load_to_ready_seconds"),
        "inference_total_seconds":sum(times) if times else None, "median_ms":1000*median(times) if times else None,
        "wss_peak_mib":stats.get("windows_peak_working_set_mib"), "min_available_mib":stats.get("minimum_system_available_mib"),
        "peak_cpu_percent":stats.get("maximum_sampled_process_cpu_percent"), "avg_cpu_percent":None,
    }


def historical_pages():
    source = {int(item["region_id"].removeprefix("page-")): item
              for item in inputs_for("gguf","pages")}
    initialize=load(ROOT/"benchmark-data/history/inventory.json")
    win=next(ROOT / row["path"] for row in initialize["evidence"]["windows"]["files"]
             if Path(row["path"]).suffix==".md").parent
    original=win.parents[2]/"images"
    win_seconds=(1.799,0.974,1.087,0.688,0.728)
    results = {name: [] for name in ("windows","v5-mobile","pp-structure","gguf")}
    for page,row in source.items():
        expected=row["input_sha256"]
        if sha(original/f"{page}.jpg")!=expected or not (win/f"{page:03d}"/"text.txt").is_file():
            raise ValueError(f"Historical WinRT evidence mismatch: {page}")
        results["windows"].append({"page":page,"input_sha256":expected,"seconds":win_seconds[page-1]})
        folder=ROOT/"outputs"/("paddleocr-1-20261126-212151" if page==1 else f"paddleocr-2-5-20261126-214508/{page}")
        previous=load(folder/"timing.json")
        if previous.get("source_sha256_unchanged") is False or not (folder/"text.txt").is_file():
            raise ValueError(f"Historical v5 page evidence failed: {page}")
        results["v5-mobile"].append({"page":page,"input_sha256":expected,"seconds":previous["inference_seconds"]})
        if page in (3,5):
            previous=load(ROOT/"outputs/pp-structure"/str(page)/"timing.json")
            if previous["sha256"]!=expected:
                raise ValueError(f"Historical structure source mismatch: {page}")
            results["pp-structure"].append({"page":page,"input_sha256":expected,
                                             "seconds":previous["inference_seconds"],"tables":previous["tables"]})
    gguf=load(ROOT/"outputs/paddleocr-vl-gguf/run-20261127-230323/metrics.json")
    for row in gguf["requests"]:
        page=row["page"]
        expected=source[page]["input_sha256"]
        if row["source_sha256"]!=expected or row["status"]!="completed":
            raise ValueError(f"Historical GGUF evidence mismatch: {row['id']}")
        results["gguf"].append({"page":page,"input_sha256":expected,"scope":row["prompt"],"seconds":row["wall_seconds"]})
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    runs=[summarize(path.parent) for scope in ("regions","pages")
          for path in sorted((BUNDLE/scope).glob("*/*/metrics.json"))]
    runs.extend(summarize_gguf(path) for path in sorted((BUNDLE/"pages/gguf").glob("*/*/metrics.json")))
    report={"assessment":"engineering_only","human_eligible_n":0,
            "character_error_rate":None,"formula_exact_match_rate":None,"runs":runs,
            "verified_historical_pages":historical_pages()}
    if args.output:
        save(args.output,report)
    else:
        print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
