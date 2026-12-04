# Windows 本机数学试卷 OCR

## 使用

本机工具沿用已验证的 Python 3.12 x64 环境与官方 CPU 权重。RapidOCR 3.9.2 和 ONNX Runtime 1.32.0 在 RapidOCR 虚拟环境的包目录。PaddleOCR 与 PaddlePaddle CPU 3.2.0、PaddleX 3.2.1 及 psutil 在现有结构环境的包目录。模型权重来自各阶段官方来源；项目内基准记录保存 SHA-256 和来源。当前针对既有 Windows 工作区，缺少必需本地权重时报告错误。

准备一张名为 test-page.jpg 的合成示例，在项目 PowerShell 启动识别。

```powershell
& .\benchmark\start-system.ps1 -Mode analyze -Images 'test-page.jpg'
& .\benchmark\start-system.ps1 -Mode analyze -Profile layout -FormulaLimit 1 -Images 'test-page.jpg'
```

`fast` 运行 Small，出现空页时用 v5 Mobile 补充。`layout` 加入 PP-StructureV3，公式限额由调用者指定。`-ReuseLayout` 仅复用与当前原图 SHA-256 一致的已有版面证据，并在输出中标明。JPEG、MPO 首帧和 PNG 支持 EXIF 校正。一个作业的各模型串行运行，当前内存低于 1.5 GiB 暂停推理。实际失败记录在作业目录。

## 回环 API

```powershell
& .\benchmark\start-system.ps1 -Mode serve -Port 8768
```

从服务终端读取随机本机调用密钥，后续请求在 `X-OCR-Key` 头中传入。服务只监听 `127.0.0.1`。上传上限为 24 MiB，单张图最多 30 MP。当前上传接口同步处理，客户端需配置足够的请求时间。

| 路径 | 输入或输出 |
| --- | --- |
| `GET /v1/health` | 接口及模式版本 |
| `POST /v1/jobs` | JPEG 或 PNG 原始字节；可选 `X-OCR-Profile` 和 `X-OCR-Formula-Limit` |
| `GET /v1/jobs/<job_id>` | 识别结果、状态和独立人工修正 |
| `POST /v1/jobs/<job_id>/corrections` | JSON 字段 `region_id`、`corrected_text` 和 `reviewer` |

结果使用 `schema_version: 1`。每页保留原图 SHA-256、校正尺寸、题目候选、原图半开坐标、印刷文字候选、原始 OCR、表格细胞框及 HTML、公式原文或 LaTeX、彩色笔迹候选、引擎版本、耗时和复核标记。未测量的分区域耗时保留为空。原图、原始识别结果、人工修正分别保存。测试使用新作业目录，历史 OCR 和评分记录保持原样。

## 适用边界

题目切分和笔迹分类采用候选规则，仍需人工确认。重叠、低置信度、黑色手写、复杂图形、数学关键符号和表格逻辑是当前人工复核项目。GGUF 为受控的局部辅助路线，整页超限作为失败记录。当前接口用于 Windows 本机离线集成，微信小程序跨设备访问需独立部署及授权方案。

## 本机回归

五张原图均完成系统回归。每张使用真实 Small 推理和一个按需 Plus-M 请求，版面按输入哈希复用 3 页新实测和 2 页历史实测。输出 22 个题目候选、4 个表格和 5 条专用公式结果。候选数用于覆盖说明。另通过回环 API 的真实上传、结果读取和合成人工修正保存验证，修正独立于原始结果。19 项合成测试通过。

整页原图可能是多帧 MPO。本工具采用与历史基准一致的首帧。原始文件保持原样。

## 官方来源与许可证

- [RapidOCR v3.9.2 模型清单](https://github.com/RapidAI/RapidOCR/blob/v3.9.2/python/rapidocr/default_models.yaml)及 [RapidOCR 模型许可说明](https://github.com/RapidAI/RapidOCR/blob/main/python/MODEL_LICENSES.md)
- [PaddleOCR 许可证](https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE)及 [FormulaNet 官方使用说明](https://www.paddleocr.ai/v3.0.2/en/version3.x/module_usage/formula_recognition.html)
- [官方 GGUF 模型卡](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF)及 [llama.cpp 许可证](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE)
