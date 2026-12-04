# OCR Benchmark V2 数据与评分约定

## 目录与数据保护

公开仓库用 `docs/` 保存方案、矩阵和数据契约，用 `benchmark/` 保存评分代码和合成测试。私有数据在 Windows 项目的 `benchmark-data/` 下，原有 `images/`、`outputs/`、`reports/` 等路径仍是历史证据。

| 私有路径 | 含义 |
| --- | --- |
| `benchmark-data/history/inventory.json` | 来源和历史状态索引，含本机引用 |
| `benchmark-data/datasets/<dataset_id>/regions.json` | 冻结的输入、候选 ID、校验值和坐标空间 |
| `benchmark-data/datasets/<dataset_id>/gold.json` | 人工签核文字、范围和签核依据 |
| `benchmark-data/runs/<run_id>/run.json` | 单次实测的运行头和逐区域原始结果 |
| `benchmark-data/scores/` | 私有评分结果与复核明细 |

## 标识、坐标与来源

`dataset_id` 标识一套**不变的输入区域**。第一套使用 `pilot-v1`，保持原候选 ID；同 ID 的边界或像素改变后，用新的数据集版本，保留旧 ID 的来源关联。整页、局部题目、公式和单元格使用原记录粒度。跨历史来源只有核对原图、坐标空间和裁图后才能关联，文件名相似不能建立对应。

区域清单使用 `schema_version: 1`、`dataset_id` 和 `regions`。每条至少含 `region_id`、`kind`、`page_id`、`input_path`、`input_sha256` 和 `bbox`。边界为半开 `[x0,y0,x1,y1]`，左上原点，声明坐标图像尺寸、EXIF 处理及与原图的关系。保留模型输出的原始多边形。对缩小版使用其原生坐标，不将比例换算当作人工核准。表格源保留行、列、跨行跨列和父表 ID。保留历史候选 ID、关联 ID 和源记录位置。

## 运行记录

`run.json` 使用 `schema_version: 1`、`dataset_id`、`run_id`、`planned_region_ids` 和 `results`。每个计划 ID 对应且仅对应一条结果。模型名、权重发布版本或哈希、软件版本、设备、线程、预处理参数、输入、时间、运行日志和来源记录在本机。历史缺测字段用 `null` 或说明缺测原因。建议单独记录 `model`、`settings`、`initialization_ms`、`peak_working_set_mib` 和 `inference_timing_scope`。所有耗时为单调时钟的毫秒，内存用 MiB。多阶段模块分别记录。

`results` 每条含 `region_id`、`kind`、`input_sha256`、`status`、`raw_text`、`inference_ms`，以及失败时的 `failure_reason`。状态为 `completed`、`empty`、`failed`、`stopped`、`not_run`。成功保留原始文本。空输出保留空串。失败、停止和未运行用 `null`，部分返回单独记录在原始产物中。置信度、文本框、表格结构、提示词、原始产物路径随来源保留。可选 `question_complete` 为审阅者对本次题干结果的人工布尔判定，提供时一并写 `completeness_review`，含 `source: human`、`reviewer`、`reviewed_at`。未核对用空值。表格结构和题目漏检要保留独立人工复核。

## 金标准

`gold.json` 使用 `schema_version: 1`、`dataset_id` 和 `annotations`。每条含 `region_id`、`kind`、`input_sha256`、`review_source`、`text_status`、`scope_status`、`reference_text`、`reviewer` 和 `reviewed_at`。只有 `review_source == human`、文字和边界皆为 `confirmed`、审核人和带时区的签核时间有效且输入哈希一致，才计入识别质量分母。其余项保留草案。OCR 结果与标准答案始终是不同字段。

## 评分

- CER 以 Levenshtein 插入、删除和替换之和除以金标准字符数。输出微平均计数、分母和同一批次按区域类型的分组。仅做 Unicode NFC 和换行统一，空格、数学标记及符号保留。比较 LaTeX 和 Unicode 时，先人工约定表示层并保留变换版本及原文。
- 公式完全匹配率以全文相等的公式数除以可评分的公式数。已确认的空识别按不匹配计。
- 关键符号以固定列表计数，从全文 Levenshtein 对齐抽取小数点、运算符、分数线、括号、比较符号和循环标记的编辑。任何涉及列表中字符的插入、删除或替换记一次，除以参考中列表字符数。多插入时可超过 100%。歧义时按替换、删除、插入顺序回溯。多位格式和二维分数仍需逐项人工核对。
- 题目完整率为人工确认完整数除以已人工核对完整性的题目数，同时报告待核对项。检测、阅读顺序和结构的全面验收需独立的整页人工真值。
- 耗时汇总覆盖实际有计时的区域，包含样本数、总和、中位数；同时给出全运行的初始化、物理工作集峰值和状态计数。超时、失败及未运行仍保留，在质量指标中单独报告未评分覆盖。无有效分母的指标为 `null`。新引擎横比仅使用同数据集、同版本、同范围的共同可评分样本。

本机使用现有 Python 3.12。在项目根目录运行：

```powershell
& '.venv-rapidocr-v6/Scripts/python.exe' -B -m benchmark.score --run benchmark-data/runs/pilot-v6/run.json --gold benchmark-data/datasets/pilot-v1/gold.json
& '.venv-rapidocr-v6/Scripts/python.exe' -B -m unittest discover -s benchmark -p 'test_*.py'
```

评分默认写到终端，使用 `--output` 指定新文件时拒绝覆盖。逐项转换和评分结果留本机，公开只汇总。
