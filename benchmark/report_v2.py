"""Materialize the local OCR benchmark comparison from recorded runs."""
import csv
import json

from benchmark.execute_v2 import BUNDLE, ROOT, inputs_for, load, save
from benchmark.engineering_summary import historical_pages, summarize, summarize_gguf

NAMES = {"v6-medium":"PP-OCRv6 Medium","v6-small":"PP-OCRv6 Small","v5-mobile":"PP-OCRv5 Mobile",
         "formula-plus-m":"PP-FormulaNet Plus-M","structure":"PP-StructureV3","gguf":"PaddleOCR-VL 1.6 GGUF"}


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def verify(runs):
    expected = {item["region_id"]: item["input_sha256"] for item in inputs_for("v6-medium","regions")}
    for directory in runs:
        plan = load(directory/"inputs.json")
        actual = {row["region_id"]:row["input_sha256"] for row in plan}
        if actual != expected or len(plan) != len(expected):
            raise ValueError(f"Region inputs do not match: {directory.parent.name}")


def mark(value, places=2):
    return "待测量" if value is None else f"{value:.{places}f}"


def collect():
    dirs = sorted((BUNDLE/"regions").glob("*/batch/metrics.json")) + sorted((BUNDLE/"pages").glob("*/batch/metrics.json"))
    verified = [p.parent for p in dirs if p.parents[2].name == "regions" and p.parents[1].name in
                {"v6-medium", "v6-small", "v5-mobile", "v5-mobile-retry2"}]
    verify(verified)
    runs = [summarize(path.parent) for path in dirs]
    gguf = [summarize_gguf(path) for path in sorted((BUNDLE/"pages/gguf/batch").glob("*/metrics.json"))]
    old = historical_pages()
    return { "dataset_id":"pilot-v2", "human_gold_eligible":0,"character_error_rate":None,
             "formula_exact_match_rate":None,"historical":old,"new_runs":runs+gguf}


def main():
    data = collect()
    lines = ["# OCR Benchmark V2 统一工程对照","",
        "人工签核分母为 0。准确率、CER 和公式完全匹配率均待核对。非空输出计数用于运行覆盖。",
        "同一批 24 个冻结区域用于三版通用 OCR；9 个独立公式用于 Plus-M。一个拟排除区域未运行。整页以同一批 5 张原图核对来源。",
        "各模型分开运行。表内批次耗时按模型调用求和，GGUF 使用本地请求墙钟。CPU 百分比以占满一个逻辑核为 100%。",
        "", "## 本轮批次","",
        "| 流程 | 范围 | 非空 | 空输出 | 失败或停止 | 调用总秒数 | 中位毫秒 | 初始化秒 | 峰值工作集 MiB | 峰值 CPU % |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in data["new_runs"]:
        count = row["counts"]
        failed = count.get("failed",0) + count.get("stopped",0) + count.get("memory_guard",0)
        lines.append(f"| {NAMES[row['engine']]} | {row['scope']} | {count.get('completed',0)} | {count.get('empty',0)} | "
                     f"{failed} | {mark(row['inference_total_seconds'],3)} | {mark(row['median_ms'])} | "
                     f"{mark(row['initialization_seconds'],3)} | {mark(row['wss_peak_mib'])} | {mark(row['peak_cpu_percent'])} |")
    lines.extend(["", "## 历史复用与覆盖", "",
                  "Windows.Media.Ocr 与 PaddleOCR v5 的 5 张整页结果沿用历史原始结果。PP-StructureV3 复用 2 页，GGUF 复用一项整页及五项局部公式/表格请求。整页旧记录按原定义保留，未采集的资源数据待测量。",
                  "", "## 定性差异", "",
                  "- 定性核对关注空输出、小数点、循环小数、填空括号、比较圆圈、运算符和数字位数。样本级人工比对另存本机。",
                  "- 通用 OCR 文本与 Plus-M 的 LaTeX 保持各自原始表示。",
                  "- 手写遮挡、图形、跨栏及表格布局均作为独立人工复核项目。结构化单元格保留父表及坐标。",
                  "", "## 本机产物", "",
                  "同目录为脱敏外的本机运行树。每次冒烟及批次包含输入账本、引擎配置、逐项原文、失败日志和资源采样。历史 OCR 与人工记录未修改。"])
    report=ROOT/"reports/ocr-benchmark-v2-engineering-report.md"
    with report.open("x",encoding="utf-8",newline="\n") as file:
        file.write("\n".join(lines)+"\n")
    save(BUNDLE/"engineering-summary.json",data)
    with (BUNDLE/"region-comparison.csv").open("x",encoding="utf-8-sig",newline="") as file:
        column=["engine","region_id","input_sha256","status","inference_ms","process_cpu_ms","raw_text","failure_reason"]
        writer=csv.DictWriter(file,fieldnames=column,extrasaction="ignore")
        writer.writeheader()
        for path in sorted((BUNDLE/"regions").glob("*/batch/results.jsonl")):
            for row in read_rows(path):
                writer.writerow({"engine":path.parent.parent.name,**row})
    print(report)


if __name__=="__main__":
    main()
