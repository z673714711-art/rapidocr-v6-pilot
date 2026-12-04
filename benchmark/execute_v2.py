"""Run a frozen OCR benchmark set serially under a Windows memory guard."""
import argparse
import csv
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import site
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
THREADS = 4
MIB = 1024**2
GUARD = 1536 * MIB
V6_PACKAGES = ROOT / ".venv-rapidocr-v6/Lib/site-packages"
PADDLE_PACKAGES = ROOT / ".venv-ppstructure/Lib/site-packages"
BUNDLE = ROOT / "benchmark-data/runs/v2-engineering"
RAPID_CONFIG = {
    "small": ("090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
              "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884"),
    "medium": ("92078b7355007ccfffcd4c8cd441a3afd4538904d06881b29a155e1e679907c2",
               "eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b"),
}
CLS_HASH = "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False, indent=2)
        out.write("\n")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def path_info(path, expected=None):
    digest = sha(path)
    if expected is not None and digest != expected:
        raise ValueError(f"Model integrity check failed: {path.name}")
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": digest}


def inputs_for(engine, scope):
    manifest = load(ROOT / "benchmark-data/datasets/pilot-v2/regions.json")
    selected = set(manifest["score_candidate_ids"])
    items = [item for item in manifest["regions"] if item["region_id"] in selected]
    if scope == "pages":
        photos = {}
        for item in items:
            key = item["page_id"]
            photos[key] = {"region_id": f"page-{key}", "kind": "page",
                           "input_path": item["original_image_path"],
                           "input_sha256": item["original_image_sha256"]}
        return [photos[key] for key in sorted(photos) if engine != 'structure' or key in {'1','2','4'}]
    if engine == "formula-plus-m":
        items = [item for item in items if item["kind"] == "formula"]
    return items


def rapid(size):
    site.addsitedir(str(V6_PACKAGES))
    from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR
    model_dir = V6_PACKAGES / "rapidocr/models"
    trained_dir = model_dir if size == "small" else BUNDLE / "weights"
    files = {
        "Det": trained_dir / f"PP-OCRv6_det_{size}.onnx",
        "Rec": trained_dir / f"PP-OCRv6_rec_{size}.onnx",
        "Cls": model_dir / "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    }
    models = {role: path_info(path, digest)
              for (role, path), digest in zip(files.items(), (*RAPID_CONFIG[size], CLS_HASH), strict=True)}
    settings = {
        "EngineConfig.onnxruntime.intra_op_num_threads": THREADS,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "Det.ocr_version": OCRVersion.PPOCRV6, "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Det.model_type": ModelType(size), "Rec.model_type": ModelType(size),
    }
    for role, path in files.items():
        settings[f"{role}.model_path"] = str(path)
        settings[f"{role}.engine_type"] = EngineType.ONNXRUNTIME
    started = time.perf_counter()
    model = RapidOCR(params=settings)
    init = time.perf_counter() - started
    providers = {key: getattr(model, f"text_{key.lower()}").session.session.get_providers() for key in files}
    if any(provider != ["CPUExecutionProvider"] for provider in providers.values()):
        raise RuntimeError(f"CPU provider verification failed: {providers}")

    def predict(rgb):
        result = model(rgb, use_det=True, use_cls=True, use_rec=True)
        if result.txts is None:
            return "", []
        text = "\n".join(result.txts)
        lines = [{"text": word, "confidence": float(score), "polygon": region.tolist()}
                 for word, score, region in zip(result.txts, result.scores, result.boxes, strict=True)]
        return text, lines

    return predict, {"versions": {p: version(p) for p in ("rapidocr", "onnxruntime", "numpy")},
                     "models": models, "initialization_seconds": init,
                     "settings": {"providers": providers, "threads": THREADS, "inter_op_threads": 1,
                                  "orientation_classifier": True, "text_score": 0.5}}


def paddle_common():
    site.addsitedir(str(PADDLE_PACKAGES))
    for name, value in {
        "PADDLE_HOME": str(BUNDLE / "runtime/paddle"), "PADDLE_PDX_CACHE_HOME": str(BUNDLE / "runtime/paddlex"),
        "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True", "PADDLE_PDX_MODEL_SOURCE": "BOS",
    }.items():
        os.environ[name] = value
    import numpy
    import paddle

    if paddle.is_compiled_with_cuda() or paddle.device.get_device() != "cpu":
        raise RuntimeError("Paddle CPU verification failed")
    return numpy, {p: version(p) for p in ("paddleocr", "paddlepaddle", "paddlex", "numpy")}


def paddle_model(engine):
    np, versions = paddle_common()
    common = {"device": "cpu", "enable_mkldnn": False, "cpu_threads": THREADS}
    begun = time.perf_counter()
    if engine == "v5-mobile":
        from paddleocr import PaddleOCR
        cache = ROOT / ".cache/paddle/paddlex/mathocr-test"
        det, rec = "PP-OCRv5_mobile_det", "PP-OCRv5_mobile_rec"
        original = load(ROOT / "outputs/rapidocr-v6-pilot/batch-v5.json")["models"]
        models = {name: path_info(cache / f"{name}_infer/inference.pdiparams", original[role]["sha256"])
                  for role,name in (("Det",det),("Rec",rec))}
        settings = {"use_doc_orientation_classify":False,"use_doc_unwarping":False,"use_textline_orientation":False,
                    "text_det_limit_side_len":2400,"text_det_limit_type":"max","text_rec_score_thresh":0}
        model = PaddleOCR(text_detection_model_name=det, text_recognition_model_name=rec,
                          text_detection_model_dir=(cache / f"{det}_infer").relative_to(ROOT).as_posix(),
                          text_recognition_model_dir=(cache / f"{rec}_infer").relative_to(ROOT).as_posix(), **settings, **common)

        def predict(rgb):
            result = next(iter(model.predict(np.ascontiguousarray(np.asarray(rgb)[:,:,::-1]))))
            text = "\n".join(result["rec_texts"])
            lines = [{"text": str(word), "confidence": float(score), "polygon": np.asarray(box).tolist()}
                     for word, score, box in zip(result["rec_texts"], result["rec_scores"],result["rec_polys"],strict=True)]
            return text, lines
    elif engine == "formula-plus-m":
        from paddleocr import FormulaRecognition
        name = "PP-FormulaNet_plus-M"
        directory = BUNDLE / "weights" / f"{name}_infer"
        models = {name: path_info(directory / "inference.pdiparams")}
        settings = {"batch_size": 1}
        model = FormulaRecognition(model_name=name, model_dir=directory.relative_to(ROOT).as_posix(), **common)

        def predict(rgb):
            result = next(iter(model.predict(np.ascontiguousarray(np.asarray(rgb)[:,:,::-1]), batch_size=1)))
            return result.get("rec_formula") or "", result.json
    elif engine == "structure":
        from unittest.mock import patch
        from paddleocr import PPStructureV3
        from paddlex.inference.pipelines.layout_parsing.pipeline_v2 import _LayoutParsingPipelineV2

        manifest = load(ROOT / "outputs/pp-structure/models.json")
        settings = {
            "use_doc_orientation_classify": False, "use_doc_unwarping": False,
            "use_textline_orientation": False, "use_seal_recognition": False,
            "use_formula_recognition": False, "use_chart_recognition": False,
            "use_table_recognition": True, "use_region_detection": True, "text_det_limit_type": "max",
            "text_det_limit_side_len": 2400, "text_recognition_batch_size": 6,
        }
        common["cpu_threads"] = 6
        options, models = {}, {}
        for entry in manifest["models"]:
            role, name, directory = entry["component"], entry["name"], ROOT / entry["directory"]
            options[f"{role}_model_name"] = name
            options[f"{role}_model_dir"] = directory.relative_to(ROOT).as_posix()
            models[role] = {"identity":name,"weights":path_info(directory/"inference.pdiparams"),
                            "official_release":entry["official_registry_release"],
                            "archive_sha256":entry["archive_sha256"]}
        create_model = _LayoutParsingPipelineV2.create_model

        def enabled_model(self, config, **kwargs):
            if config.get("model_name") == "PP-Chart2Table" and not self.use_chart_recognition:
                return None
            return create_model(self, config, **kwargs)

        with patch.object(_LayoutParsingPipelineV2, "create_model", enabled_model):
            model = PPStructureV3(**options, **common, **settings)

        def predict(rgb):
            prediction, = model.predict(np.ascontiguousarray(np.asarray(rgb)[:,:,::-1]),
                                        use_table_orientation_classify=False)
            native = prediction.json
            return "\n".join(native["res"]["overall_ocr_res"]["rec_texts"]), native
    else:
        raise ValueError(f"Unsupported Paddle model: {engine}")
    return predict, {"versions": versions, "models": models, "initialization_seconds": time.perf_counter()-begun,
                     "settings": {**common, **settings}}


def worker(args, folder):
    started = time.perf_counter()
    predict, metadata = rapid(args.engine[3:]) if args.engine.startswith("v6-") else paddle_model(args.engine)
    from PIL import Image, ImageOps

    save(folder / "engine.json", {**metadata, "startup_to_ready_seconds":time.perf_counter()-started,
                                  "python":sys.version.split()[0]})
    print(f"{args.engine} ready", flush=True)
    plan = load(folder / "inputs.json")
    with (folder / "results.jsonl").open("x", encoding="utf-8") as output:
        for index, row in enumerate(plan, 1):
            record = {**row, "status":"failed","raw_text":None, "raw_result":None, "inference_ms":None}
            try:
                path = ROOT / row["input_path"]
                if sha(path) != row["input_sha256"]:
                    raise ValueError("Frozen input hash mismatch")
                with Image.open(path) as image:
                    rgb = ImageOps.exif_transpose(image).convert("RGB")
                wall, cpu = time.perf_counter(), time.process_time()
                try:
                    text, raw = predict(rgb)
                finally:
                    record["inference_ms"] = round((time.perf_counter()-wall)*1000,3)
                    record["process_cpu_ms"] = round((time.process_time()-cpu)*1000,3)
                record.update(raw_text=text, raw_result=raw, status="completed" if text.strip() else "empty")
            except Exception as error:
                record["failure_reason"] = f"{type(error).__name__}: {error}"
                record["traceback"] = traceback.format_exc()
            output.write(json.dumps(record, ensure_ascii=False)+"\n")
            output.flush()
            print(f"{args.engine} {index}/{len(plan)} {row['region_id']} {record['status']} {record['inference_ms']} ms",flush=True)
            if record["status"]=="failed" or (args.mode=="smoke" and record["status"]!="completed"):
                return 1
    return 0


def supervise(args, folder):
    site.addsitedir(str(PADDLE_PACKAGES))
    import psutil

    plan = inputs_for(args.engine,args.scope)
    if args.mode=="smoke":
        plan = plan[:1]
    else:
        smoke = load(folder.parent / "smoke" / "metrics.json")
        if smoke["status"]!="completed" or smoke["counts"]["completed"]!=1 or smoke["input_hashes"][0]!=plan[0]["input_sha256"]:
            raise ValueError("The same-route smoke test must succeed first")
    folder.mkdir(parents=True)
    save(folder / "inputs.json", [{key:row[key] for key in ("region_id","kind","input_path","input_sha256")} for row in plan])
    before = psutil.virtual_memory().available
    available_min, peak, cpu_seconds, max_cpu = before, 0, 0.0, 0.0
    guard_reason = None
    code = None
    begin = time.perf_counter()
    if before < GUARD:
        guard_reason = "Memory check before model start"
    else:
        with (folder / "process.log").open("xb") as log, (folder / "resources.csv").open("x", newline="") as file:
            process = subprocess.Popen([sys.executable,"-B","-X","utf8","-m","benchmark.execute_v2",
                args.engine,args.mode,"--scope",args.scope,"--attempt",str(args.attempt),"--worker"],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            watched = psutil.Process(process.pid)
            watched.cpu_percent()
            writer = csv.writer(file)
            writer.writerow(["elapsed_s","available_mib","working_set_mib","peak_working_set_mib","cpu_percent","cpu_seconds"])
            while process.poll() is None:
                available = psutil.virtual_memory().available
                available_min = min(available_min,available)
                try:
                    info = watched.memory_info()
                    current_peak = info.peak_wset
                    percent = watched.cpu_percent()
                    cpu_time = watched.cpu_times()
                    cpu_seconds=max(cpu_seconds,cpu_time.user+cpu_time.system)
                    peak=max(peak,current_peak)
                    max_cpu=max(max_cpu,percent)
                    writer.writerow([round(time.perf_counter()-begin,3),round(available/MIB,2),
                        round(info.rss/MIB,2),round(current_peak/MIB,2),percent,round(cpu_seconds,3)])
                    file.flush()
                except psutil.NoSuchProcess:
                    break
                if available < GUARD or time.perf_counter()-begin > args.timeout:
                    guard_reason = "Memory guard stopped run" if available < GUARD else "Run time limit"
                    process.kill()
                    break
                time.sleep(0.5)
            code=process.wait()
    completed_rows = {}
    results=folder/"results.jsonl"
    if results.exists():
        for line in results.read_text(encoding="utf-8").splitlines():
            row=json.loads(line)
            completed_rows[row["region_id"]]=row
    counts=dict.fromkeys(("completed","empty","failed","stopped","not_run"),0)
    timeline=[]
    for item in plan:
        key=item["region_id"]
        status=completed_rows.get(key,{}).get("status")
        if status is None:
            status=("stopped" if guard_reason else "failed") if len(timeline)==len(completed_rows) else "not_run"
        counts[status]+=1
        timeline.append({"region_id":key,"status":status})
    wall=time.perf_counter()-begin
    save(folder/"metrics.json",{"engine":args.engine,"scope":args.scope,"mode":args.mode,
        "status":"stopped" if guard_reason else "failed" if code else "completed","exit_code":code,
        "guard_reason":guard_reason,"counts":counts,"timeline":timeline,
        "input_hashes":[item["input_sha256"] for item in plan],"timestamp":datetime.now().astimezone().isoformat(),
        "wall_seconds":wall,"sample_seconds":0.5,"working_set_peak_sampled_mib":round(peak/MIB,2),
        "minimum_system_available_mib":round(available_min/MIB,2),"process_cpu_seconds_sampled":cpu_seconds,
        "process_cpu_percent_peak_sampled":max_cpu, "process_cpu_average_sampled":round(100*cpu_seconds/wall,2)})
    print(f"{args.engine} {args.mode}: {counts}; sampled peak {peak/MIB:.1f} MiB; available minimum {available_min/MIB:.1f} MiB",flush=True)
    return 1 if guard_reason or code else 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine",choices=("v6-medium","v6-small","v5-mobile","formula-plus-m","structure"))
    parser.add_argument("mode",choices=("smoke","batch"))
    parser.add_argument("--scope",choices=("regions","pages"),default="regions")
    parser.add_argument("--timeout",type=int,default=1000)
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--attempt",type=int,choices=(1,2),default=1)
    args=parser.parse_args()
    run_dir = args.engine if args.attempt == 1 else f"{args.engine}-retry{args.attempt}"
    folder=BUNDLE/args.scope/run_dir/args.mode
    return worker(args,folder) if args.worker else supervise(args,folder)


if __name__=="__main__":
    raise SystemExit(main())
