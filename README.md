# Business License Extraction System based on PaddleOCR-VL
# 基于 PaddleOCR-VL 的高鲁棒性营业执照信息提取系统

这是一个面向工业级应用的营业执照信息结构化提取系统。它摒弃了传统的 OCR+坐标规则方案，创新性地采用 **端侧视觉语言模型 (PaddleOCR-VL 0.9B)** 进行版面理解，结合 **动态正则切片 (Dynamic Regex Slicing)** 与 **多重后处理风控**，实现了对新旧版式、多栏布局、模糊、旋转及字段粘连等复杂场景的高精度提取。

---

## 🌟 核心特性 (Key Features)

*   **高鲁棒性版面理解**：利用 VLM 的语义理解能力，天然解决“左右分栏”、“图文混排”等传统 OCR 难以处理的旧版执照问题。
*   **智能图像预处理**：
    *   **自动纠偏**：基于 EXIF 和宽高比自动检测并修正竖拍图片，防止 OCR 识别为空。
    *   **自适应压缩**：自动将图片压缩至最优分辨率（~1024px），平衡显存占用与识别精度，支持秒级推理。
*   **多重防幻觉机制**：
    *   **字段黑名单**：严防“信用信息”、“网址”等干扰词被误提为公司名称。
    *   **经营范围熔断**：通过“关键词防火墙”精准截断经营范围，防止吸入页脚、注册资本等无关信息。
    *   **去重逻辑**：自动检测并清洗模型生成的重复文本（复读机现象）。
*   **完全离线化部署**：支持将模型权重下载至本地，在无外网环境（Intranet/Air-gapped）下稳定运行。

---

## 📂 项目结构 (Project Structure)

建议的工程目录结构如下：

```text
license_project/
├── images/                  # [输入] 存放待检测的营业执照图片 (.jpg, .png)
├── output/                  # [输出] 存放结果 JSON 和日志
│   └── all_results.json     # 最终汇总的结构化数据
├── models/                  # [可选] 本地模型权重目录
│   ├── PaddleOCR-VL/        # VLM 主模型文件
│   └── PP-DocLayoutV2/      # 版面分析模型文件
├── run_vlm.py               # 主程序入口
└── README.md                # 本说明文档
```

---

## 🛠️ 环境安装 (Installation)

本项目依赖 **PaddlePaddle (GPU版)**。推荐使用 `uv` 进行纯净环境管理。

### 1. 创建虚拟环境
```bash
# 创建并激活环境
uv venv .venv
source .venv/bin/activate
```

### 2. 安装核心依赖
**注意**：PaddleOCR-VL 需要特定版本的 Paddle 和 safetensors。

```bash
# 1. 安装 pip (uv 环境默认不带)
uv pip install pip

# 2. 安装 PaddlePaddle GPU (适配 CUDA 11.8/12.x)
python -m pip install paddlepaddle-gpu==3.2.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/

# 3. 安装 PaddleOCR 文档解析版
python -m pip install -U "paddleocr[doc-parser]"

# 4. 安装 Linux 专用 safetensors (必须)
python -m pip install https://paddle-whl.bj.bcebos.com/nightly/cu126/safetensors/safetensors-0.6.2.dev0-cp38-abi3-linux_x86_64.whl

# 5. 安装图像处理库
python -m pip install pillow requests
```

---

## 📥 模型准备 (Model Setup)

您可以选择 **自动下载** 或 **本地加载**。

### 方式 A：自动下载 (推荐首次运行)
直接运行代码，程序会自动将模型下载到 `~/.paddlex/official_models/` 目录。
*   **优点**：简单。
*   **缺点**：服务器需要外网连接。

### 方式 B：本地加载 (推荐生产环境)
1.  将自动下载好的模型文件复制到项目目录下的 `models/` 文件夹。
2.  确保 `run_vlm.py` 中的 `__init__` 部分指向该路径：
    ```python
    # 示例代码配置
    vlm_dir = os.path.join(current_dir, "models", "PaddleOCR-VL")
    self.pipeline = PaddleOCRVL(model_name=vlm_dir)
    ```

---

## 🚀 运行 (Usage)

1.  将待测试图片放入 `images/` 目录。
2.  运行主程序：

```bash
python run_vlm.py
```

3.  程序将在控制台实时输出进度，并在结束后生成 `output/all_results.json`。

---

## 🧠 技术原理 (Algorithm)

本系统采用 **V31 版本的混合架构**，处理流程如下：

1.  **预处理 (Pre-process)**：
    *   读取图片 EXIF 信息矫正方向。
    *   检测高宽比，若为竖图强制旋转 -90 度。
    *   RGB 格式转换与分辨率压缩（Max 1024px）。
2.  **推理 (Inference)**：
    *   调用 PaddleOCR-VL 模型，获取结构化的 `parsing_res_list`（包含文本内容、坐标、标签）。
3.  **解析与清洗 (Parsing & Cleaning)**：
    *   **逐块正则匹配**：遍历 VLM 输出的文本块，利用正则表达式提取 9 大字段。
    *   **行内切片**：针对字段粘连（如“法定代表人张三住所...”），利用正则边界进行精准切分。
    *   **短尾巴拼接**：针对地址换行问题，自动识别并拼接下一行非 Key 内容。
    *   **经营范围熔断**：检测到“注册资本”、“成立日期”等关键词出现在经营范围中时，立即截断。
4.  **兜底 (Fallback)**：
    *   如果标准流程未提取到“名称”或“代码”，启动全文全局正则搜索进行补全。

---

## 📊 输出示例 (Output Example)

`output/all_results.json` 将包含如下格式：

```json
[
  {
    "filename": "business_1.jpeg",
    "status": "SUCCESS",
    "cost_seconds": 4.52,
    "data": {
      "统一社会信用代码": "91440300MA5FL54C1C",
      "名称": "领医医生集团（深圳）有限公司",
      "类型": "有限责任公司",
      "法定代表人": "黄小飞",
      "住所": "深圳市前海深港合作区前湾一路1号A栋201室",
      "成立日期": "2019年04月29日",
      "营业期限": "永续",
      "经营范围": "医疗投资；医疗技术开发...",
      "注册资本": "500万元"
    }
  }
]
```

## ⚠️ 常见问题 (FAQ)

*   **Q: 报错 `ValueError: Unknown argument: model_dir`?**
    *   A: PaddleX 新版接口参数变动，请确保在代码中使用 `model_name` 而不是 `model_dir` 来指定本地路径。
*   **Q: OCR 返回为空?**
    *   A: 通常是因为图片是竖着拍的。请确保代码中开启了 `_auto_rotate` 逻辑。
*   **Q: 显存不足 (OOM)?**
    *   A: 请调低配置中的 `MAX_SIZE` (如改为 800)，或检查服务器是否有其他进程占用显存。

---
*Powered by PaddleOCR-VL & Custom Engineering Optimization*
```