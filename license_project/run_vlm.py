import os
import re
import json
import time
import requests
import base64
import logging
from paddleocr import PaddleOCRVL
from PIL import Image, ImageOps

# ================= 配置 =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "images")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
FINAL_JSON_PATH = os.path.join(OUTPUT_DIR, "all_results.json")
MAX_SIZE = 1024
# =======================================

logging.basicConfig(level=logging.INFO, format='%(message)s')


class LicenseParserV31:
    def __init__(self):
        logging.info("🚀 加载 PaddleOCR-VL 模型 (本地模式)...")

        # 1. 定义本地路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        model_root = os.path.join(current_dir, "models")

        # VLM 主模型路径 (指向你复制进去的 PaddleOCR-VL 文件夹)
        vlm_dir = os.path.join(model_root, "PaddleOCR-VL")

        # 2. 显式指定路径加载
        try:
            # [关键修改]
            # 1. 参数名必须是 model_name
            # 2. 传入绝对路径，PaddleX 会自动识别这是本地模型
            # 3. 去掉 layout_model_dir (它会自动使用默认/缓存的版面模型，强行指定容易报错)
            self.pipeline = PaddleOCRVL(model_name=vlm_dir)
            logging.info(f"✅ 本地模型加载成功: {vlm_dir}")
        except Exception as e:
            logging.error(f"❌ 模型加载失败: {e}")
            # 如果本地路径失败，回退到自动模式
            logging.info("⚠️ 尝试使用默认缓存加载...")
            self.pipeline = PaddleOCRVL()

        # 1. 字段正则 (保持 V29 的稳健正则)
        self.field_rules = {
            "统一社会信用代码": re.compile(r"(?:代码|注册号|税号)[^0-9A-Z]{0,10}([0-9A-Z]{15,18})"),
            "名称": re.compile(
                r"(?:名\s*称|企\s*业\s*名\s*称)[^:：\w\n]*[:：]?\s*([\u4e00-\u9fa5()（）a-zA-Z0-9]+(?:公司|商行|店|部|中心|厂|院|社))"),
            "类型": re.compile(r"(?:类\s*型|主\s*体\s*类\s*型)[^:：\w\n]*[:：]?\s*([^\n]+)"),
            "法定代表人": re.compile(
                r"(?:法定代表人|经营者|负责人|投资人)[^:：\w\n]*[:：]?\s*([\u4e00-\u9fa5a-zA-Z\s\.]{2,50})"),
            # 稍微放宽长度以容纳提取后再清洗
            "住所": re.compile(r"(?:住\s*所|经营场所|地\s*址)[^:：\w\n]*[:：]?\s*([^\n]+)"),
            "成立日期": re.compile(
                r"(?:成立日期|注册日期)[^0-9\n]*((?:20\d{2}|19\d{2})[^0-9]*\d{1,2}[^0-9]*\d{1,2}[日]?)"),
            "营业期限": re.compile(r"(?:营业期限|经营期限|有效期)[^:：\w\n]*[:：]?\s*([^\n]+)"),
            "经营范围": re.compile(r"(?:经营范围|许可项目)[^:：\w\n]*[:：]?\s*([\s\S]+)"),
            "注册资本": re.compile(r"(?:注册资本|实收资本)[^:：\w\n]*[:：]?\s*([^\n]+)")
        }

        # 2. 锚点词 (用于自我诊断)
        self.anchors = ["统一社会信用代码", "营业执照", "名称", "类型", "法定代表人", "注册资本", "成立日期"]

        # 3. 清洗规则
        self.invalid_names = [
            "信用信息", "公示系统", "网址", "扫码", "登记备案", "年度报告", "国家市场",
            "监督管理", "营业执照", "副本", "统一社会", "经相关部", "具体经营", "统一社"
        ]
        self.invalid_types = ["信用信息", "年度报告", "登记备案", "国家企业", "扫码", "统一社"]

        # 经营范围截断词
        self.scope_stops = [
            "http", "登记机关", "市场监督", "重要提示", "商事主体", "★", "副本编号", "须知", "扫描二维码",
            "注册资本", "成立日期", "营业期限", "住所", "统一社会信用代码", "类型", "法定代表人"
        ]

    def _preprocess_image(self, img_path, rotate=False):
        try:
            img = Image.open(img_path)
            img = ImageOps.exif_transpose(img)
            # 智能旋转
            if rotate or (img.height > img.width * 1.5):
                img = img.rotate(-90, expand=True)

            if max(img.size) > MAX_SIZE:
                scale = MAX_SIZE / max(img.size)
                img = img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.LANCZOS)

            if img.mode != 'RGB': img = img.convert('RGB')
            temp_path = img_path + f".{int(time.time())}.temp.jpg"
            img.save(temp_path, format="JPEG", quality=85)
            return temp_path
        except:
            return None

    def _check_result_validity(self, data, full_text):
        score = 0
        if data["统一社会信用代码"]: score += 2
        if data["名称"]: score += 2
        if data["成立日期"]: score += 1
        anchor_hits = sum(1 for a in self.anchors if a in full_text)
        return score >= 2 or anchor_hits >= 3

    def _clean_field(self, key, val):
        if not val: return ""
        val = re.sub(r'<[^>]+>', '', val)  # 去除 HTML
        val = val.strip().strip("_:：").strip()

        if key == "名称":
            val = val.replace("名称", "")
            for bad in self.invalid_names:
                if bad in val: return ""
            if len(val) > 40 or len(val) < 2: return ""

        if key == "类型":
            if len(val) > 30: return ""
            for bad in self.invalid_types:
                if bad in val: return ""
            for stop in ["法定", "经营", "住", "成立"]:
                if stop in val: val = val.split(stop)[0]

        # [关键修改] 法定代表人清洗增强
        if key == "法定代表人":
            # 1. 去除 "姓名"
            val = val.replace("姓名", "").strip()
            # 2. 遇到换行符截断 (名字不会跨行)
            val = val.split('\n')[0].strip()
            # 3. 遇到其他字段名截断 (防止吸入 "公司类型" "经营范围" 等)
            for stop in ["公司类型", "类型", "经营", "注册", "成立", "住所", "营业"]:
                if stop in val:
                    val = val.split(stop)[0]
            # 4. 去除末尾残留的单字 (如 "住")
            if len(val) > 1 and val.endswith("住"): val = val[:-1]

            val = val.strip()

        if key == "成立日期":
            if val[-1].isdigit(): val += "日"
            val = val.replace(" ", "")

        if key == "经营范围":
            for length in range(3, 20):
                pat = r'(.{' + str(length) + r',}?)\1{3,}'
                match = re.search(pat, val)
                if match:
                    val = val[:match.start()] + match.group(1)
                    break

            min_idx = len(val)
            for stop in self.scope_stops:
                idx = val.find(stop)
                if idx != -1 and idx < min_idx:
                    min_idx = idx
            val = val[:min_idx].strip()
            val = re.sub(r'\d{4}年\d{1,2}月\d{1,2}日.*$', '', val)

        if key == "营业期限":
            if "经营范围" in val: val = val.split("经营范围")[0]
            val = val.replace("年月日", "").strip()

        return val.strip()

    def _extract_from_vlm_output(self, outputs):
        res = {k: "" for k in self.field_rules.keys()}

        all_blocks = []
        for page_res in outputs:
            if isinstance(page_res, dict):
                blocks = page_res.get('parsing_res_list', [])
            else:
                blocks = getattr(page_res, 'parsing_res_list', [])

            for block in blocks:
                content = block.get('content', '') if isinstance(block, dict) else getattr(block, 'content', '')
                if content.strip():
                    all_blocks.append(content.strip())

        full_text = "\n".join(all_blocks)

        for i, text in enumerate(all_blocks):
            for key, pattern in self.field_rules.items():
                if res[key]: continue

                m = pattern.search(text)
                if m:
                    raw_val = m.group(1)
                    clean_val = self._clean_field(key, raw_val)
                    if clean_val:
                        res[key] = clean_val

                    if not clean_val and i + 1 < len(all_blocks):
                        next_text = all_blocks[i + 1]
                        if not any(k in next_text for k in ["类型", "住所", "法定", "代码"]):
                            clean_next = self._clean_field(key, next_text)
                            if clean_next: res[key] = clean_next

        if not res["统一社会信用代码"]:
            m = re.search(r'(?<![0-9A-Z])([159Y][0-9A-Z]{17})(?![0-9A-Z])', full_text)
            if m: res["统一社会信用代码"] = m.group(1)

        if not res["名称"]:
            header_text = "\n".join(all_blocks[:5])
            candidates = re.findall(r'([\u4e00-\u9fa5()（）]{2,25}(?:公司|商行|店|部|中心|厂))', header_text)
            for cand in candidates:
                if not any(bad in cand for bad in self.invalid_names) and "有限" not in cand:
                    if cand != "有限责任公司":
                        res["名称"] = cand
                        break

        if not res["类型"]:
            for t in ["有限责任公司", "股份有限公司", "个人独资", "个体工商户"]:
                if t in full_text: res["类型"] = t; break

        if "有效期" in full_text and not res["营业期限"]:
            m = re.search(r'(\d{4}年\d+月\d+日\s*至\s*\d{4}年\d+月\d+日)', full_text)
            if m: res["营业期限"] = m.group(1)

        return res, full_text

    def process_all(self):
        if not os.path.exists(INPUT_DIR): return
        if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

        files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        files.sort(key=lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split('([0-9]+)', s)])

        all_results = []
        print(f"🚀 V31 最终微调版 (修复法人字段污染)...")

        for idx, f in enumerate(files):
            print(f"[{idx + 1}/{len(files)}] {f} ...", end="", flush=True)
            path = os.path.join(INPUT_DIR, f)
            t_start = time.time()

            work_path = self._preprocess_image(path, rotate=False)
            status = "SUCCESS"

            try:
                outputs = self.pipeline.predict(work_path)
                data, full_text = self._extract_from_vlm_output(outputs)

                if not self._check_result_validity(data, full_text):
                    print(" ⚠️ 重试...", end="", flush=True)
                    if os.path.exists(work_path): os.remove(work_path)
                    work_path = self._preprocess_image(path, rotate=True)

                    outputs_retry = self.pipeline.predict(work_path)
                    data_retry, full_text_retry = self._extract_from_vlm_output(outputs_retry)

                    if self._check_result_validity(data_retry, full_text_retry):
                        data = data_retry
                        print(" ✅", end="", flush=True)
                    else:
                        print(" ❌", end="", flush=True)
                        status = "LOW_CONFIDENCE"

                cost = time.time() - t_start
                print(f" ({cost:.2f}s)")
                all_results.append({"filename": f, "status": status, "cost_seconds": round(cost, 2), "data": data})

            except Exception as e:
                print(f" ❌ {e}")
                all_results.append({"filename": f, "status": "ERROR", "data": {}})

            if work_path and os.path.exists(work_path): os.remove(work_path)

        with open(FINAL_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"\n💾 结果已保存: {FINAL_JSON_PATH}")


if __name__ == "__main__":
    LicenseParserV31().process_all()