"""Reuse the existing local llama.cpp monitor for the uncovered whole-page requests."""
import argparse
import importlib.util
from pathlib import Path
import sys
import site

from benchmark.execute_v2 import BUNDLE, PADDLE_PACKAGES, ROOT, inputs_for, load, save, sha


def load_monitor():
    site.addsitedir(str(PADDLE_PACKAGES))
    path = ROOT / "work/paddleocr-vl-gguf/run_inference.py"
    spec = importlib.util.spec_from_file_location("historical_gguf_monitor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke","batch"))
    args=parser.parse_args()
    monitor=load_monitor()
    from PIL import Image, ImageOps

    historical=ROOT/"outputs/paddleocr-vl-gguf"
    models=load(historical/"models.json")
    installation=load(historical/"llama-installation.json")
    for model in models["files"]:
        local = ROOT / monitor.MODELS / model["official_filename"]
        if local.stat().st_size != model["bytes"] or sha(local) != model["sha256"]:
            raise RuntimeError(f"GGUF cache verification failed: {model['official_filename']}")
    engine_folder=BUNDLE/"pages/gguf"
    smoke=engine_folder/"smoke"
    folder=engine_folder/args.mode
    if args.mode=="batch":
        metrics=list(smoke.glob("run-*/metrics.json"))
        if len(metrics)!=1 or load(metrics[0])["status"]!="completed":
            raise RuntimeError("Run and confirm the same-route smoke first")
    folder.mkdir(parents=True)
    jobs=[]
    for item in inputs_for("gguf","pages"):
        page=int(item["region_id"].split("-")[-1])
        if page==4:
            continue
        source=ROOT/item["input_path"]
        if sha(source)!=item["input_sha256"]:
            raise RuntimeError(f"Frozen original does not match: page {page}")
        path=folder/f"page-{page}.png"
        with Image.open(source) as image:
            upright=ImageOps.exif_transpose(image).convert("RGB")
            upright.save(path)
        jobs.append({"id":f"page-{page}","source":item["input_path"],"source_sha256":item["input_sha256"],
                     "input_file":str(path.relative_to(ROOT)),"input_sha256":sha(path),"page":page,
                     "input_size":list(upright.size),"prompt":"OCR:"})
        if args.mode=="smoke":
            break
    save(folder/"inputs.json",jobs)
    save(folder/"models.json",models)
    save(folder/"llama-installation.json",installation)
    monitor.OUTPUT=folder
    return monitor.main()


if __name__=="__main__":
    sys.exit(main())
