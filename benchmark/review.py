"""Serve the frozen local OCR review dataset on a loopback-only web page."""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import file_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from secrets import token_urlsafe
from tempfile import NamedTemporaryFile
from threading import RLock
from urllib.parse import unquote, urlsplit
import webbrowser

from benchmark.score import signed

DECISIONS = ("confirmed", "needs_revision", "ambiguous", "not_a_valid_sample")
KINDS = ("question", "formula", "table_cell")
LAYER_CHOICES = ("unchecked", "printed_only", "handwriting", "teacher_marks", "both", "uncertain")
GEOMETRY_CHOICES = ("unchecked", "clear", "present", "uncertain")


class ValidationError(ValueError):
    pass


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def checksum(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(payload, file, ensure_ascii=False, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            file.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def form_text(form, key, max_length):
    value = form.get(key, "")
    if not isinstance(value, str) or len(value) > max_length:
        raise ValidationError(f"字段格式错误或过长：{key}")
    return value


def table_fields(values, required):
    if not isinstance(values, dict):
        raise ValidationError("请填写表格结构。")
    result = {"parent": form_text(values, "parent", 100).strip()}
    for field in ("row", "column", "rowspan", "colspan"):
        value = values.get(field)
        if value is not None and (type(value) is not int or value < 1 or value > 1000):
            raise ValidationError("请使用从 1 开始的表格行列和正整数跨度。")
        result[field] = value
    if required and not all(result.values()):
        raise ValidationError("确认单元格范围前，请核对父表、行列和跨行跨列。")
    return result


class ReviewState:
    def __init__(self, path, dataset_id, regions):
        self.path = path
        self.dataset_id = dataset_id
        self.regions = regions
        self.lock = RLock()
        self.records = self._read()

    def _read(self):
        if not self.path.exists():
            return {}
        state = read_json(self.path)
        if state["schema_version"] != 1 or state["dataset_id"] != self.dataset_id:
            raise ValidationError("本机进度属于不同数据集或版本。")
        records = state["records"]
        for region_id, decision in records.items():
            if (region_id not in self.regions or decision["input_sha256"] != self.regions[region_id]["input_sha256"]
                    or decision["status"] not in DECISIONS):
                raise ValidationError("已有审核记录与当前冻结输入不一致。")
        return records

    def save(self, form):
        region_id = form.get("region_id")
        if region_id not in self.regions:
            raise ValidationError("候选 ID 无效。")
        status = form.get("status")
        if status not in DECISIONS:
            raise ValidationError("请选择一项审核状态。")
        reviewer = form_text(form, "reviewer", 80).strip()
        note = form_text(form, "note", 3000).strip()
        reference = form_text(form, "reference_text", 16000)
        accepted_text = form.get("text_confirmed", False)
        if not reviewer:
            raise ValidationError("请填写审核签名。")
        if status != "confirmed" and not note:
            raise ValidationError("请填写修订、歧义或排除的原因。")
        if type(accepted_text) is not bool or (accepted_text and not reference.strip()):
            raise ValidationError("确认参考文字前，请填写核对后的印刷文字。")
        region = self.regions[region_id]
        if status == "confirmed" and region.get("revision_action") == "excluded":
            raise ValidationError("该项拟排除，需重新建版后才能计分。请选择排除、需要修订或无法判断。")
        layer = form.get("layer", "unchecked")
        overlap = form.get("overlap", "unchecked")
        clipped = form.get("clipped", "unchecked")
        if layer not in LAYER_CHOICES or overlap not in GEOMETRY_CHOICES or clipped not in GEOMETRY_CHOICES:
            raise ValidationError("请选择有效的笔迹、重叠和截断状态。")
        proposed_kind = form.get("proposed_kind") or region["kind"]
        if proposed_kind not in KINDS:
            raise ValidationError("候选类别无效。")
        if status == "confirmed" and proposed_kind != region["kind"]:
            raise ValidationError("类别有变化时请标记为需要修订。")
        table = None
        if proposed_kind == "table_cell":
            table = table_fields(form.get("table") or {}, required=status == "confirmed")
        with self.lock:
            existing = self._read()
            current_revision = existing.get(region_id, {}).get("revision", 0)
            if type(form.get("revision")) is not int or form["revision"] != current_revision:
                raise ValidationError("该项已在其他窗口更新，请刷新后再保存。")
            item = {
                "revision": current_revision + 1, "input_sha256": region["input_sha256"],
                "status": status, "review_source": "human", "reviewer": reviewer,
                "reviewed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "reference_text": reference, "text_confirmed": accepted_text,
                "proposed_kind": proposed_kind, "question_parent": form_text(form, "question_parent", 100).strip(),
                "reading_order": form_text(form, "reading_order", 100).strip(),
                "layer": layer, "overlap": overlap, "clipped": clipped, "table": table, "note": note,
            }
            existing[region_id] = item
            atomic_json(self.path, {"schema_version": 1, "dataset_id": self.dataset_id, "records": existing})
            self.records = existing
            return item

    def eligible(self):
        return [
            {"region_id": region_id, "kind": self.regions[region_id]["kind"],
             "input_sha256": entry["input_sha256"], "review_source": "human",
             "reviewer": entry["reviewer"], "reviewed_at": entry["reviewed_at"],
             "reference_text": entry["reference_text"], "scope_status": "confirmed",
             "text_status": "confirmed"}
            for region_id, entry in self.records.items()
            if entry["status"] == "confirmed" and entry["text_confirmed"]
            and self.regions[region_id].get("revision_action") != "excluded"
            and entry["reference_text"].strip() and signed(entry, "review_source")
        ]

    def progress(self):
        counts = Counter(x["status"] for x in self.records.values())
        return {**{status: counts[status] for status in DECISIONS},
                "pending": len(self.regions) - sum(counts.values()), "eligible": len(self.eligible())}

    def export(self):
        progress = self.progress()
        if progress["pending"] or progress["needs_revision"] or progress["confirmed"] != progress["eligible"]:
            raise ValidationError("请处理待审核、待修订及未确认参考文字的项目。")
        return {"schema_version": 1, "dataset_id": self.dataset_id, "annotations": self.eligible()}


def index(rows, key):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValidationError("审核输入存在重复候选。")
    return result


def safe_path(root, path):
    path = (root / path).resolve()
    if not path.is_relative_to(root):
        raise ValidationError("媒体路径超出项目。")
    return path


def load_dataset(root, dataset_id="pilot-v1"):
    if dataset_id not in {"pilot-v1", "pilot-v2"}:
        raise ValidationError("未知审核版本。")
    datasets = root / "benchmark-data/datasets"
    folder = datasets / dataset_id
    review_dir = root / "benchmark-data/reviews" / dataset_id
    catalog = read_json(folder / "regions.json")
    gold = read_json(folder / "gold.json")
    source_catalog = catalog if dataset_id == "pilot-v1" else read_json(datasets / "pilot-v1/regions.json")
    source_gold = gold if dataset_id == "pilot-v1" else read_json(datasets / "pilot-v1/gold.json")
    results = read_json(root / "outputs/rapidocr-v6-pilot/per-region-results.json")
    if catalog["dataset_id"] != dataset_id or gold["dataset_id"] != dataset_id:
        raise ValidationError("数据集与审核起点不匹配。")
    regions = index(catalog["regions"], "region_id")
    references = index(gold["annotations"], "region_id")
    originals = index(source_catalog["regions"], "region_id")
    historical_references = index(source_gold["annotations"], "region_id")
    historical = index(results["records"], "id")
    if len(regions) != 25 or any(set(data) != set(regions) for data in
                                 (references, originals, historical_references, historical)):
        raise ValidationError("冻结清单、参考与原识别结果的 25 个候选不一致。")
    notes_path = root / "benchmark-data/reviews/pilot-v1/precheck.json"
    notes = read_json(notes_path).get("regions", {}) if notes_path.exists() else {}
    pages, crops, old_crops, public_records = {}, {}, {}, []

    for key, region in regions.items():
        ref, history = references[key], historical[key]
        original_record, old_ref = originals[key], historical_references[key]
        crop_hash = region["input_sha256"]
        page = region["page_id"]
        x0, y0, x1, y1 = region["bbox"]
        width, height = region["coordinate_image_size"]
        original_width, original_height = region["original_image_upright_size"]
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height and width * original_height == height * original_width):
            raise ValidationError(f"裁剪坐标或原图比例不一致：{key}")
        crop = safe_path(root, region["input_path"])
        old_crop = safe_path(root, original_record["input_path"])
        if (checksum(crop) != crop_hash or ref["input_sha256"] != crop_hash or ref["kind"] != region["kind"]
                or checksum(old_crop) != original_record["input_sha256"]
                or history["crop_sha256"] != original_record["input_sha256"]
                or history["bbox"] != original_record["bbox"] or old_ref["reference_text"] != history["reference"]):
            raise ValidationError(f"裁图、参考或历史记录不一致：{key}")
        if page != original_record["page_id"] or region["original_image_sha256"] != original_record["original_image_sha256"]:
            raise ValidationError(f"新旧候选与原图关联不一致：{key}")
        original = safe_path(root, region["original_image_path"])
        original_evidence = (original, region["original_image_sha256"])
        if page not in pages and checksum(original) != original_evidence[1]:
            raise ValidationError(f"原图校验失败：{page}")
        if page in pages and pages[page] != original_evidence:
            raise ValidationError(f"原图映射冲突：{page}")
        pages[page] = original_evidence
        crops[key], old_crops[key] = crop, old_crop
        old_signed = bool(history["signed_text"] and old_ref["text_status"] == "confirmed" and signed(old_ref, "review_source"))
        ref_signed = bool(ref["text_status"] == "confirmed" and signed(ref, "review_source"))
        precheck = notes.get(key, {}).copy()
        if dataset_id == "pilot-v2":
            precheck.update(instruction=region["revision_note"], table=region.get("table"))
        public_records.append({
            "region_id": key, "kind": region["kind"], "page_id": page, "bbox": region["bbox"],
            "polygons": region.get("polygons"), "revision_action": region.get("revision_action"),
            "content_tags": region.get("content_tags", []),
            "coordinate_size": region["coordinate_image_size"], "original_size": region["original_image_upright_size"],
            "reference": ref["reference_text"], "historically_signed": ref_signed,
            "old_reference": old_ref["reference_text"], "old_signed": old_signed,
            "precheck": precheck, "history_scope_note": history["scope_note"],
            "v5": (history.get("v5") or {}).get("recognized_text"),
            "v6": (history.get("v6") or {}).get("recognized_text"),
        })
    if len(pages) != 5:
        raise ValidationError("原图页数与冻结清单不一致。")
    return ReviewState(review_dir / "decisions.json", dataset_id, regions), public_records, pages, crops, old_crops


class Handler(BaseHTTPRequestHandler):
    def send_content(self, code, body, content_type="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                         "img-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, code, data):
        self.send_content(code, json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def allowed_host(self):
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    def do_GET(self):
        if not self.allowed_host():
            self.send_json(403, {"error": "请使用该服务的 127.0.0.1 地址。"})
            return
        path = urlsplit(self.path).path
        route, _, key = path[1:].partition("/")
        if path == "/":
            self.send_content(200, self.server.html, "text/html; charset=utf-8")
        elif path == "/api/bootstrap":
            store = self.server.store
            with store.lock:
                self.send_json(200, {"dataset_id": store.dataset_id, "regions": self.server.regions,
                                     "decisions": store.records, "progress": store.progress(), "token": self.server.token})
        elif path == "/api/gold":
            try:
                with self.server.store.lock:
                    self.send_json(200, self.server.store.export())
            except ValidationError as error:
                self.send_json(409, {"error": str(error)})
        elif route in {"page", "crop", "old-crop"}:
            sources = {"page":self.server.pages, "crop":self.server.crops, "old-crop":self.server.old_crops}[route]
            file = sources.get(unquote(key))
            if file is None:
                self.send_json(404, {"error": "找不到该图像。"})
            else:
                try:
                    image = file.read_bytes()
                except OSError:
                    self.log_error("local image is unreadable")
                    self.send_json(500, {"error": "本机图像读取失败。"})
                else:
                    self.send_content(200, image, "image/jpeg" if route == "page" else "image/png")
        else:
            self.send_json(404, {"error": "页面不存在。"})

    def do_POST(self):
        if (not self.allowed_host() or self.headers.get("Origin") != f"http://127.0.0.1:{self.server.server_port}"
                or self.headers.get("X-Review-Token") != self.server.token):
            self.send_json(403, {"error": "请从本机审核页面保存。"})
            return
        if self.path != "/api/review":
            self.send_json(404, {"error": "请求地址无效。"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 1 <= size <= 120000:
                raise ValidationError("保存请求为空或过长。")
            form = json.loads(self.rfile.read(size))
            if not isinstance(form, dict):
                raise ValidationError("保存请求格式有误。")
            with self.server.store.lock:
                item = self.server.store.save(form)
                self.send_json(200, {"decision": item, "progress": self.server.store.progress()})
        except (ValueError, TypeError) as error:
            self.send_json(400, {"error": str(error)})
        except OSError:
            self.log_error("local review write failed")
            self.send_json(500, {"error": "无法写入本机审核进度，请检查目录权限和磁盘空间。"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int)
    parser.add_argument("--dataset", choices=("pilot-v1", "pilot-v2"), default="pilot-v1")
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    store, regions, pages, crops, old_crops = load_dataset(root, args.dataset)
    port = args.port if args.port is not None else (8767 if args.dataset == "pilot-v2" else 8766)
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.store, server.regions, server.crops, server.old_crops = store, regions, crops, old_crops
        server.pages = {key: file for key, (file, _) in pages.items()}
        server.token = token_urlsafe(32)
        server.html = Path(__file__).with_suffix(".html").read_bytes()
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"{url} | {store.dataset_id} | {len(regions)} regions", flush=True)
        if args.open_browser:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    main()
