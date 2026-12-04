"""Local Windows math-paper OCR CLI and loopback HTTP interface."""
import argparse
from datetime import datetime
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import site
import subprocess
import sys
from threading import Lock
import time
from urllib.parse import urlsplit
from uuid import uuid4

from benchmark.execute_v2 import BUNDLE, GUARD, MIB, PADDLE_PACKAGES, ROOT, load, paddle_model, rapid, save, sha
from benchmark.review import atomic_json

JOBS = ROOT / "benchmark-data/system/jobs"
QUESTION = re.compile(r"^\s*(?:第\s*)?([1-9]\d?)\s*[.．、)]\s*(?!\d)")
SECTION = re.compile(r"^\s*[一二三四五六七八九十]+[、．.]")
MATH = re.compile(r"[×÷=○〇]|(?<=\d)[+−/\-](?=\d)|\d+\.\d+|循环小数|数轴")
CJK = re.compile(r"[\u3400-\u9fff]")
LIMIT = 24 * MIB
WORK_LOCK = Lock()
SOURCE_FORMATS = {"JPEG", "MPO", "PNG"}


def clip_box(points, size):
    pairs = [(int(point[0]), int(point[1])) for point in points]
    if not pairs:
        return None
    x,y = zip(*pairs)
    x0,y0 = max(0,min(x)), max(0,min(y))
    x1,y1 = min(size[0],max(x)), min(size[1],max(y))
    return [x0,y0,x1,y1] if x1>x0 and y1>y0 else None


def overlap(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))


def item(key, kind, bbox, stage=None, text="", confidence=None, flags=None):
    flags=list(flags or ())
    return {"region_id":key,"kind":kind,"bbox":bbox,"raw_text":text,"confidence":confidence,
            "engine":stage["model"] if stage else None,"versions":stage.get("versions") if stage else None,
            "inference_ms":None,"status":"candidate","failure_reason":None,
            "requires_review":bool(flags),"review_flags":flags}


def group_questions(lines, size):
    anchors=[]
    section=0
    seen=set()
    for line in lines:
        raw=line["raw_text"]
        if SECTION.match(raw):
            section+=1
            continue
        match=QUESTION.match(raw)
        if match and CJK.search(raw) and line["bbox"][0]<size[0]*0.39 and (section,match[1]) not in seen:
            seen.add((section,match[1]))
            anchors.append((line["bbox"][1],match[1]))
    if not anchors and not lines:
        return []
    starts=anchors or [(0,None)]
    if anchors and anchors[0][0]>size[1]*0.20:
        starts=[(0,None),*anchors]
    questions=[]
    for i,(top,number) in enumerate(starts):
        end=starts[i+1][0] if i+1<len(starts) else size[1]
        if end<=top:
            continue
        members=[row for row in lines if top<=row["bbox"][1]<end]
        questions.append({"region_id":f"q-{i+1:03d}","kind":"question","number":number,
                          "bbox":[0,top,size[0],end],"line_ids":[row["region_id"] for row in members],
                          "raw_text":"\n".join(row["raw_text"] for row in members),
                          "printed_candidate_text":"\n".join(row["printed_candidate_text"] for row in members
                                                             if row["printed_candidate_text"]),
                          "status":"candidate","requires_review":True,
                          "review_flags":["verify_question_boundary","unknown_handwriting"]})
    return questions


def native_layout(stages, size):
    structure=next((stage for stage in stages if stage["model"]=="structure" and stage["status"]=="completed"),None)
    if not structure:
        return [],[]
    raw=structure["raw_result"]["res"]
    layout=[]
    for index,block in enumerate(raw.get("parsing_res_list",[]),1):
        bbox=block["block_bbox"]
        box=clip_box([bbox[:2],bbox[2:]],size)
        if box:
            layout.append(item(f"layout-{index:03d}",block["block_label"],box,structure,block.get("block_content") or "",
                               flags=["verify_layout"]))
    tables=[]
    table_blocks=[row for row in layout if row["kind"]=="table"]
    for index,raw_table in enumerate(raw.get("table_res_list",[])):
        if index<len(table_blocks):
            box=table_blocks[index]["bbox"]
        else:
            cells=raw_table.get("cell_box_list",[])
            points=[point for cell in cells for point in (cell[:2],cell[2:])]
            box=clip_box(points,size)
        if box:
            table=item(f"table-{index+1:03d}","table",box,structure,
                       flags=["verify_cell_structure","verify_cell_text"])
            table.update(html=raw_table.get("pred_html"), cells=raw_table.get("cell_box_list",[]))
            tables.append(table)
    return layout,tables


def assemble(job_id, digest, size, stages, colored_boxes):
    text_stages=[stage for stage in stages if stage["model"] in {"v6-small","v5-mobile"}
                 and stage.get("raw_text","").strip()]
    preferred=text_stages[0] if text_stages else {"raw_text":"","lines":[],"model":None}
    notes=[]
    lines=[]
    for n,line in enumerate(preferred["lines"],1):
        box=clip_box(line["polygon"],size)
        if box is None:
            continue
        ink=any(overlap(box,mark)>0 for mark in colored_boxes)
        confidence=line["confidence"]
        raw=line["text"]
        flags=(["colored_ink_overlap"] if ink else []) + (["low_confidence"] if confidence<0.75 else [])
        if MATH.search(raw):
            flags.append("verify_math")
        record=item(f"txt-{n:03d}","text",box,preferred,raw,confidence,flags)
        record["polygon"]=line["polygon"]
        record["content_class"]="unknown" if ink or confidence<0.75 else "printed_candidate"
        record["printed_candidate_text"]=raw if record["content_class"]=="printed_candidate" else None
        lines.append(record)
    lines.sort(key=lambda row:(row["bbox"][1],row["bbox"][0]))
    for index,box in enumerate(colored_boxes,1):
        notes.append(item(f"ink-{index:03d}","colored_ink",box,flags=["verify_ink_origin"]))
    formulas=[]
    for line in lines:
        if MATH.search(line["raw_text"]) and len(CJK.findall(line["raw_text"]))<2:
            formulas.append(item("formula-"+line["region_id"],"formula",line["bbox"],preferred,
                                 line["raw_text"],line["confidence"],["verify_math","verify_handwriting"]))
    questions=group_questions(lines,size)
    for question in questions:
        question.update(engine=preferred["model"],versions=preferred.get("versions"),
                        confidence=None,inference_ms=None,failure_reason=None)
    layout,tables=native_layout(stages,size)
    header=[{key:value for key,value in stage.items() if key not in {"raw_text","raw_result","lines","colored_boxes"}}
            for stage in stages]
    return {"schema_version":1,"job_id":job_id,"page_id":"page-1","input_sha256":digest,"upright_size":list(size),
            "coordinate_space":"upright_original_pixels",
            "status":"completed" if preferred["raw_text"] else "empty",
            "raw_text":preferred["raw_text"],"stages":header,"questions":questions,"layout":layout,
            "formula_candidates":formulas,"tables":tables,"colored_ink":notes,
            "regions":[*lines,*questions,*layout,*tables,*formulas,*notes],
            "limitations":["question_segmentation_heuristic","unverified_handwriting",
                           "manual_math_and_table_review_required"]}


def save_correction(folder,key,text,reviewer):
    if not isinstance(text,str) or len(text)>16000 or not isinstance(reviewer,str) or not reviewer.strip() or len(reviewer)>80:
        raise ValueError("Invalid review text or reviewer")
    result=load(folder/"result.json")
    if key not in {entry["region_id"] for entry in result["regions"]}:
        raise ValueError("Unknown region ID")
    entry={"region_id":key,"corrected_text":text,"reviewer":reviewer.strip(),
           "review_source":"human","reviewed_at":datetime.now().astimezone().isoformat(timespec="seconds")}
    with (folder/"corrections.jsonl").open("a",encoding="utf-8") as file:
        file.write(json.dumps(entry,ensure_ascii=False)+"\n")
    return entry


def colored_regions(rgb):
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    hsv=cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2HSV)
    hue,sat,val=cv2.split(hsv)
    color=(((hue>=95)&(hue<=145))|((hue<=8)|(hue>=170)))&(sat>=95)&(val>=65)
    mask=cv2.morphologyEx(color.astype("uint8"),cv2.MORPH_CLOSE,np.ones((7,11),dtype="uint8"))
    _,_,components,_=cv2.connectedComponentsWithStats(mask)
    return [[int(x),int(y),int(x+w),int(y+h)] for x,y,w,h,area in components[1:]
            if 25<=area<rgb.width*rgb.height*0.02 and w>=5 and h>=5][:200]


def model_child(engine,folder,source):
    predict,metadata=rapid("small") if engine=="v6-small" else paddle_model(engine)
    from PIL import Image, ImageOps
    Image.MAX_IMAGE_PIXELS=30_000_000
    with Image.open(source) as image:
        if image.format not in SOURCE_FORMATS or image.width*image.height>30_000_000:
            raise ValueError("Only JPEG/PNG images up to 30 megapixels are supported")
        image.seek(0)
        upright=ImageOps.exif_transpose(image).convert("RGB")
    if engine=="formula-plus-m":
        plan=load(folder/"formula-inputs.json")
        rows=[]
        for entry in plan:
            t=time.perf_counter()
            text,native=predict(upright.crop(tuple(entry["bbox"])))
            rows.append({"region_id":entry["region_id"],"inference_ms":round(1000*(time.perf_counter()-t),3),
                         "raw_text":text,"native":native,"status":"completed" if text.strip() else "empty"})
        save(folder/f"{engine}.json",{"model":engine,**metadata,"rows":rows,"status":"completed"})
        return
    start=time.perf_counter()
    text,native=predict(upright)
    elapsed=1000*(time.perf_counter()-start)
    is_text=engine in {"v6-small","v5-mobile"}
    save(folder/f"{engine}.json",{"model":engine,**metadata,"inference_ms":round(elapsed,3),
        "raw_text":text,"lines":native if is_text else [],
        "raw_result":native if not is_text else None,"upright_size":list(upright.size),
        "colored_boxes":colored_regions(upright) if is_text else [],
        "status":"completed" if text.strip() else "empty"})


def live(engine,folder,source):
    site.addsitedir(str(PADDLE_PACKAGES))
    import psutil
    available=psutil.virtual_memory().available
    if available<GUARD:
        raise RuntimeError(f"{engine}: low system memory before starting")
    minimum=available
    peak,cpu=0,0.0
    start=time.perf_counter()
    reason=None
    with (folder/f"{engine}.log").open("xb") as log:
        process=subprocess.Popen([sys.executable,"-B","-X","utf8","-m","benchmark.local_system",
                                  "worker",engine,str(folder),str(source)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        native=psutil.Process(process.pid)
        native.cpu_percent()
        while process.poll() is None:
            available=psutil.virtual_memory().available
            minimum=min(available,minimum)
            try:
                peak=max(peak,native.memory_info().peak_wset)
                cpu=max(cpu,native.cpu_percent())
            except psutil.NoSuchProcess:
                break
            if available<GUARD or time.perf_counter()-start>240:
                reason="memory_guard" if available<GUARD else "timeout"
                process.kill()
                break
            time.sleep(0.5)
        code=process.wait()
    resource={"elapsed_seconds":time.perf_counter()-start,"minimum_available_mib":round(minimum/MIB,2),
              "wss_peak_sampled_mib":round(peak/MIB,2),"peak_cpu_percent":cpu,"stop_reason":reason,"exit_code":code}
    save(folder/f"{engine}.resources.json",resource)
    if code:
        raise RuntimeError(f"{engine}: {reason or 'initialization or inference failure'}; inspect {engine}.log")
    return {**load(folder/f"{engine}.json"),"resource":resource,"evidence_mode":"live"}


def reusable_layout(digest):
    outcomes=BUNDLE/"pages/structure/batch/results.jsonl"
    if outcomes.is_file():
        for line in outcomes.read_text(encoding="utf-8").splitlines():
            record=json.loads(line)
            if record["input_sha256"]==digest and record["status"]=="completed":
                model=load(outcomes.parent/"engine.json")
                return {"model":"structure","status":"completed","raw_result":record["raw_result"],
                        "inference_ms":record["inference_ms"],"versions":model["versions"],
                        "evidence_mode":"matching_d_phase_output"}
    for page in ("3","5"):
        folder=ROOT/"outputs/pp-structure"/page
        timing=folder/"timing.json"
        if timing.is_file():
            meta=load(timing)
            if meta["sha256"]==digest:
                return {"model":"structure","status":"completed","raw_result":load(folder/"result.json"),
                        "inference_ms":meta["inference_seconds"]*1000,
                        "versions":{"paddleocr":meta["paddleocr"],"paddlepaddle":meta["paddlepaddle"]},
                        "evidence_mode":"matching_historical_output"}
    return None


def analyze(folder,source,profile,formula_limit,reuse=False):
    digest=sha(source)
    primary=live("v6-small",folder,source)
    stages=[primary]
    if primary["status"]=="empty":
        stages.append(live("v5-mobile",folder,source))
    if profile=="layout":
        evidence=reusable_layout(digest) if reuse else None
        stages.append(evidence or live("structure",folder,source))
    result=assemble(folder.name,digest,tuple(primary["upright_size"]),stages,primary["colored_boxes"])
    targets=result["formula_candidates"][:formula_limit]
    if targets:
        save(folder/"formula-inputs.json",[{"region_id":row["region_id"],"bbox":row["bbox"]} for row in targets])
        formulas=live("formula-plus-m",folder,source)
        by_id={row["region_id"]:row for row in formulas["rows"]}
        for target in targets:
            target["specialized_result"]=by_id[target["region_id"]]
        result["stages"].append({key:value for key,value in formulas.items() if key!="rows"})
    save(folder/"result.json",result)
    return result


def run_job(content, profile, formula_limit, reuse=False):
    if not content or len(content)>LIMIT:
        raise ValueError("Image is empty or exceeds 24 MiB")
    if not (content.startswith(b"\xff\xd8\xff") or content.startswith(b"\x89PNG\r\n\x1a\n")):
        raise ValueError("Expected a JPEG or PNG image")
    with WORK_LOCK:
        identifier=uuid4().hex
        folder=JOBS/identifier
        folder.mkdir(parents=True)
        source=folder/("input.jpg" if content.startswith(b"\xff") else "input.png")
        source.write_bytes(content)
        atomic_json(folder/"job.json",{"job_id":identifier,"status":"running","profile":profile,
                                       "input_sha256":hashlib.sha256(content).hexdigest()})
        try:
            output=analyze(folder,source,profile,formula_limit,reuse)
        except Exception as error:
            atomic_json(folder/"job.json",{"job_id":identifier,"status":"failed",
                                           "error":f"{type(error).__name__}: {error}"})
            raise
        atomic_json(folder/"job.json",{"job_id":identifier,"status":output["status"],"profile":profile})
        return output


class Api(BaseHTTPRequestHandler):
    def reply(self,code,data):
        body=json.dumps(data,ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type","application/json; charset=utf-8")
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authorized(self):
        return (self.headers.get("Host")==f"127.0.0.1:{self.server.server_port}"
                and secrets.compare_digest(self.headers.get("X-OCR-Key", "").encode(), self.server.token.encode()))

    def do_GET(self):
        if not self.authorized():
            return self.reply(403,{"status":"forbidden"})
        path=urlsplit(self.path).path
        if path=="/v1/health":
            return self.reply(200,{"status":"ready","schema_version":1})
        match=re.fullmatch(r"/v1/jobs/([a-f0-9]{32})",path)
        if not match:
            return self.reply(404,{"status":"not_found"})
        folder=JOBS/match[1]
        if not (folder/"job.json").is_file():
            return self.reply(404,{"status":"not_found"})
        body=load(folder/"result.json") if (folder/"result.json").is_file() else load(folder/"job.json")
        corrections=folder/"corrections.jsonl"
        if corrections.is_file():
            body["corrections"]=[json.loads(line) for line in corrections.read_text(encoding="utf-8").splitlines()]
        return self.reply(200,body)

    def do_POST(self):
        if not self.authorized():
            return self.reply(403,{"status":"forbidden"})
        path=urlsplit(self.path).path
        match=re.fullmatch(r"/v1/jobs/([a-f0-9]{32})/corrections",path)
        if path!="/v1/jobs" and not match:
            return self.reply(404,{"status":"not_found"})
        try:
            self.connection.settimeout(30)
            size=int(self.headers.get("Content-Length","0"))
            if not 1<=size<=(LIMIT if not match else 100000):
                raise ValueError("Invalid request size")
            payload=self.rfile.read(size)
            if match:
                form=json.loads(payload)
                with WORK_LOCK:
                    body=save_correction(JOBS/match[1],form["region_id"],form["corrected_text"],form["reviewer"])
            else:
                profile=self.headers.get("X-OCR-Profile","fast")
                formula_limit=int(self.headers.get("X-OCR-Formula-Limit","0"))
                if profile not in {"fast","layout"} or not 0<=formula_limit<=12:
                    raise ValueError("Invalid profile or formula limit")
                body=run_job(payload,profile,formula_limit)
            return self.reply(201,body)
        except (KeyError,TypeError,ValueError) as error:
            return self.reply(400,{"status":"invalid_input","error":str(error)})
        except FileNotFoundError:
            return self.reply(404,{"status":"not_found"})
        except (OSError,RuntimeError) as error:
            return self.reply(500,{"status":"failed","error":str(error)})


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    commands=cli.add_subparsers(dest="command",required=True)
    classify=commands.add_parser("analyze")
    classify.add_argument("image",nargs="+",type=Path)
    classify.add_argument("--profile",choices=("fast","layout"),default="fast")
    classify.add_argument("--formula-limit",type=int,choices=range(13),default=0)
    classify.add_argument("--reuse-layout",action="store_true")
    serve=commands.add_parser("serve")
    serve.add_argument("--port",type=int,default=8768)
    child=commands.add_parser("worker",help=argparse.SUPPRESS)
    child.add_argument("engine")
    child.add_argument("folder",type=Path)
    child.add_argument("source",type=Path)
    args=cli.parse_args()
    if args.command=="worker":
        model_child(args.engine,args.folder,args.source)
    elif args.command=="analyze":
        for image in args.image:
            output=run_job(image.read_bytes(),args.profile,args.formula_limit,args.reuse_layout)
            print(json.dumps({"job_id":output["job_id"],"status":output["status"],
                              "questions":len(output["questions"]),"tables":len(output["tables"])},
                             ensure_ascii=False),flush=True)
    else:
        with ThreadingHTTPServer(("127.0.0.1",args.port),Api) as server:
            server.token=secrets.token_urlsafe(30)
            print(f"http://127.0.0.1:{args.port}/ | X-OCR-Key: {server.token}",flush=True)
            server.serve_forever()


if __name__=="__main__":
    main()
