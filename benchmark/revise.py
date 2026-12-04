"""Build a reviewable dataset version from a private source-image crop plan."""

import argparse
from collections import Counter
from math import ceil, floor
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from benchmark.review import atomic_json, checksum, index, read_json, safe_path
from benchmark.score import signed


def native_shapes(shapes, grid, size):
    if not shapes or len(grid) != 2 or min(grid) <= 0:
        raise ValueError("At least one shape and a positive coordinate grid are required")
    sx, sy = (size[0] / grid[0], size[1] / grid[1])
    if sx != sy:
        raise ValueError("The measurement grid and upright page must have the same aspect ratio")
    vertices = []
    for shape in shapes:
        if len(shape) < 3 or any(not 0 <= x <= grid[0] or not 0 <= y <= grid[1] for x, y in shape):
            raise ValueError("Invalid polygon on measurement grid")
        area = sum(x0*y1-y0*x1 for (x0,y0),(x1,y1) in zip(shape,shape[1:]+shape[:1]))
        if not area:
            raise ValueError("Polygon has zero area")
        vertices.append([(round(x*sx), round(y*sy)) for x, y in shape])
    points = [point for shape in vertices for point in shape]
    left, right = min(p[0] for p in points), max(p[0] for p in points)
    top, bottom = min(p[1] for p in points), max(p[1] for p in points)
    if left >= right or top >= bottom:
        raise ValueError("Empty crop")
    return vertices, [left, top, right, bottom]


def project_box(box, old_size, new_size):
    sx, sy = new_size[0] / old_size[0], new_size[1] / old_size[1]
    x0, y0, x1, y1 = box
    return [floor(x0*sx), floor(y0*sy), ceil(x1*sx), ceil(y1*sy)]


def reference_draft(region, old, plan, action):
    reuse = (action == "retained" and "draft" not in plan and old["kind"] == region["kind"]
             and old["input_sha256"] == region["input_sha256"] and old["text_status"] == "confirmed"
             and signed(old, "review_source"))
    output = {key: region[key] for key in ("region_id", "kind", "input_sha256")}
    output.update(reference_text=plan.get("draft", old["reference_text"]), scope_status="pending",
                  review_source="human" if reuse else "ai", text_status="confirmed" if reuse else "pending",
                  reviewer=old["reviewer"] if reuse else None, reviewed_at=old["reviewed_at"] if reuse else None)
    return output


def draw_crop(image, shapes, box):
    from PIL import Image, ImageDraw

    left, top, right, bottom = box
    patch = image.crop(box).convert("RGB")
    mask = Image.new("1", (right - left, bottom - top))
    draw = ImageDraw.Draw(mask)
    for shape in shapes:
        draw.polygon([(x-left, y-top) for x,y in shape], fill=1)
    return Image.composite(patch, Image.new("RGB", patch.size, "white"), mask)


def write_visuals(output, pages, records):
    from PIL import Image, ImageDraw, ImageOps

    evidence = output / "evidence"
    evidence.mkdir()
    contact = Image.new("RGB", (1440, 1836), "#edf1f4")
    draw = ImageDraw.Draw(contact)
    for i, item in enumerate(records):
        x, y = i % 3 * 480, i // 3 * 204
        draw.rectangle((x+4, y+4, x+475, y+200), fill="white", outline="#9eb0b8")
        draw.text((x+12, y+8), f"{item['region_id']}  /  {item['revision_action']}  /  page {item['page_id']}", fill="#183544")
        with Image.open(output / "crops" / (item["region_id"] + ".png")) as source:
            tile = ImageOps.contain(source.convert("RGB"), (450,164))
        contact.paste(tile, (x+(480-tile.width)//2, y+28+(164-tile.height)//2))
    contact.save(evidence / "contact-sheet.png")

    for page, source in pages.items():
        upright = source.copy()
        upright.thumbnail((1134,1512))
        draw = ImageDraw.Draw(upright)
        sx, sy = upright.width / source.width, upright.height / source.height
        for region in (item for item in records if item["page_id"] == page):
            shapes = region.get("polygons")
            if not shapes:
                x0,y0,x1,y1 = region["bbox"]
                shapes = [[(x0,y0),(x1,y0),(x1,y1),(x0,y1)]]
            color = "#b12932" if region["revision_action"] == "excluded" else "#0754b3"
            for shape in shapes:
                line = [(int(x*sx),int(y*sy)) for x,y in shape]
                draw.line(line+[line[0]], fill=color, width=3)
            x,y = (int(region["bbox"][0]*sx),int(region["bbox"][1]*sy))
            draw.text((x+2,y+2), region["region_id"], fill="white", stroke_width=2, stroke_fill=color)
        upright.save(evidence / f"page-{page}-regions.jpg", quality=91)


def build(root, plan, output):
    from PIL import Image, ImageOps

    v1 = root / "benchmark-data/datasets/pilot-v1"
    old_catalog = read_json(v1 / "regions.json")
    old_gold = index(read_json(v1 / "gold.json")["annotations"], "region_id")
    old_regions = index(old_catalog["regions"], "region_id")
    adjustments = plan["regions"]
    if set(adjustments) != set(old_regions) or len(old_regions) != 25:
        raise ValueError("Revision plan must explicitly cover all 25 source candidates")
    final_relative = Path("benchmark-data/datasets/pilot-v2")
    pages, image_orientations, records, drafts, mapping = {}, {}, [], [], []
    (output / "crops").mkdir()
    for key, old in old_regions.items():
        if not key.isascii() or not all(part.isalnum() for part in key.split("-")):
            raise ValueError("Unsafe region ID")
        edit = adjustments[key]
        if sum(bool(edit.get(name)) for name in ("keep", "exclude", "shapes")) != 1 or not edit.get("note"):
            raise ValueError(f"Record requires one revision action and a note: {key}")
        source_crop = safe_path(root, old["input_path"])
        if checksum(source_crop) != old["input_sha256"]:
            raise ValueError(f"Historical input hash mismatch: {key}")
        page = old["page_id"]
        if page not in pages:
            original = safe_path(root, old["original_image_path"])
            if checksum(original) != old["original_image_sha256"]:
                raise ValueError(f"Original image hash mismatch: {page}")
            with Image.open(original) as source:
                image_orientations[page] = source.getexif().get(274, 1)
                pages[page] = ImageOps.exif_transpose(source).convert("RGB")
        image = pages[page]
        if image.size != tuple(old["original_image_upright_size"]):
            raise ValueError(f"EXIF-corrected size mismatch: {page}")
        name = key + ".png"
        crop = output / "crops" / name
        action = "excluded" if edit.get("exclude") else "retained" if edit.get("keep") else "revised"
        if action == "revised":
            shapes, box = native_shapes(edit["shapes"], plan["grid"], image.size)
            draw_crop(image, shapes, box).save(crop)
            source_method = "upright_original_polygon_white_outside"
        else:
            shapes = None
            box = project_box(old["bbox"], old["coordinate_image_size"], image.size)
            shutil.copyfile(source_crop, crop)
            source_method = "historical_crop_projected_onto_original"

        with Image.open(crop) as rendered:
            rendered.verify()
        with Image.open(crop) as rendered:
            pixel_size = list(rendered.size)
        if action == "revised" and pixel_size != [box[2]-box[0], box[3]-box[1]]:
            raise ValueError(f"Rendered crop size mismatch: {key}")
        fhash = checksum(crop)
        if (action != "revised") != (fhash == old["input_sha256"]):
            raise ValueError(f"Unexpected source hash comparison: {key}")
        record = {
            **old, "kind": edit.get("kind", old["kind"]),
            "bbox": box, "polygons": shapes, "coordinate_space": "original_upright_pixels",
            "coordinate_image_size": list(image.size), "input_pixel_size": pixel_size,
            "source_exif_orientation": image_orientations[page],
            "input_path": (final_relative / "crops" / name).as_posix(), "input_sha256": fhash,
            "revision_action": action, "crop_method": source_method, "revision_note": edit["note"],
            "content_tags": edit.get("tags", []), "table": edit.get("table"),
        }
        if record["kind"] == "table_cell" and not record["table"]:
            raise ValueError(f"Missing parent table and cell geometry: {key}")
        records.append(record)
        drafts.append(reference_draft(record, old_gold[key], edit, action))
        mapping.append({"old_region_id":key, "new_region_id":key if action != "excluded" else None,
                        "review_region_id":key, "page_id":page, "old_kind":old["kind"],
                        "new_kind":record["kind"] if action != "excluded" else None,
                        "old_coordinate_space":old["coordinate_space"], "old_image_size":old["coordinate_image_size"],
                        "old_bbox":old["bbox"], "old_sha256":old["input_sha256"],
                        "new_bbox":box if action != "excluded" else None,
                        "new_sha256":fhash if action != "excluded" else None,
                        "new_polygons":shapes, "disposition":action, "reason":edit["note"]})

    header = {"schema_version":1, "dataset_id":"pilot-v2"}
    stats = dict(Counter(item["revision_action"] for item in records))
    atomic_json(output / "regions.json", {**header, "source_dataset_id":old_catalog["dataset_id"],
                "score_candidate_ids":[item["region_id"] for item in records if item["revision_action"] != "excluded"],
                "regions":records})
    atomic_json(output / "gold.json", {**header, "annotations":drafts})
    atomic_json(output / "input-mapping.json", {**header, "source_dataset_id":old_catalog["dataset_id"],
                "new_coordinate_space":"original_upright_pixels", "records":mapping})
    atomic_json(output / "phase-status.json", {**header, "pages":len(pages), "dispositions":stats,
                "pending_human":len(records), "eligible":0, "score_candidate_count":len(records)-stats.get("excluded",0)})
    write_visuals(output, pages, records)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    target = args.preview or root / "benchmark-data/datasets/pilot-v2"
    if target.exists():
        parser.error(f"output already exists: {target}")
    target = target.resolve()
    if not target.is_relative_to(root) or not target.parent.is_dir():
        parser.error("output must be in an existing project directory")
    with TemporaryDirectory(dir=target.parent, prefix=".pilot-v2-") as staging:
        content = Path(staging) / "dataset"
        content.mkdir()
        stats = build(root, read_json(args.plan), content)
        if target.exists():
            parser.error(f"output appeared during build: {target}")
        content.rename(target)
    print(f"{target}: {stats}")


if __name__ == "__main__":
    main()
