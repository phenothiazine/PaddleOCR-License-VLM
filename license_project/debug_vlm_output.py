import os
import time
import json
import logging
from paddleocr import PaddleOCRVL
from PIL import Image, ImageOps

# ================= 配置 =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "images")
# 限制只测试前 5 张图，快速定位问题
TEST_LIMIT = 5
# =======================================

logging.basicConfig(level=logging.INFO, format='%(message)s')


class LicenseDebug:
    def __init__(self):
        logging.info("🚀 加载模型中...")
        self.pipeline = PaddleOCRVL()

    def _process_image(self, image_path):
        # 简单预处理，保留原图供调试
        return image_path

    def process_debug(self):
        if not os.path.exists(INPUT_DIR): return

        files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.jpg', '.png'))]
        files.sort()
        files = files[:TEST_LIMIT]  # 只看前5张

        logging.info(f"🔍 开始诊断前 {len(files)} 张图片的原始输出...\n")

        for img_file in files:
            img_path = os.path.join(INPUT_DIR, img_file)
            print(f"--- 📄 {img_file} ---")

            try:
                t0 = time.time()
                # 调用模型
                outputs = self.pipeline.predict(img_path)
                cost = time.time() - t0

                print(f"⏱️ 耗时: {cost:.2f}s")
                print("\n[👀 模型原始输出 (Raw Output)]")
                print("-" * 30)

                # 打印所有可能的输出字段
                for res in outputs:
                    if hasattr(res, 'markdown_str'):
                        print(f"Markdown:\n{res.markdown_str}")
                    elif hasattr(res, 'text_str'):
                        print(f"Text:\n{res.text_str}")
                    else:
                        print(f"Unknown Result: {res}")

                print("-" * 30 + "\n")

            except Exception as e:
                print(f"❌ 报错: {e}")


if __name__ == "__main__":
    LicenseDebug().process_debug()