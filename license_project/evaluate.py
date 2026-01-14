import json
import os
import re
import difflib

# ================= 配置区域 =================
# 算法生成的预测文件
PRED_FILE = "./output/all_results.json"
# 人工校对后的真值文件
GT_FILE = "./all_correct_results.json"
# Bad Case 输出文件
BAD_CASE_FILE = "./output/all_bad_cases.json"

# 经营范围的合格阈值 (低于此相似度会被列为 Bad Case)
SCOPE_THRESHOLD = 0.90


# ===========================================

class StrictEvaluator:
    def __init__(self, pred_path, gt_path, bad_case_path):
        self.pred_path = pred_path
        self.gt_path = gt_path
        self.bad_case_path = bad_case_path

        self.strict_fields = [
            "统一社会信用代码", "名称", "类型", "法定代表人",
            "住所", "成立日期", "营业期限", "注册资本"
        ]
        self.fuzzy_fields = ["经营范围"]

    def normalize(self, text):
        if text is None: return ""
        text = str(text).strip()
        text = text.replace('（', '(').replace('）', ')')
        text = text.replace('：', ':').replace('，', ',')
        text = re.sub(r'\s+', '', text)
        return text

    def calc_similarity(self, s1, s2):
        return difflib.SequenceMatcher(None, s1, s2).ratio()

    def load_data(self, path):
        if not os.path.exists(path):
            print(f"❌ 文件未找到: {path}")
            return {}
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return {item['filename']: item.get('data', {}) for item in data}

    def run(self):
        print(f"🚀 正在评估...\n预测: {self.pred_path}\n真值: {self.gt_path}\n")

        preds = self.load_data(self.pred_path)
        gts = self.load_data(self.gt_path)

        common_files = set(preds.keys()) & set(gts.keys())
        total_count = len(common_files)

        if total_count == 0:
            print("❌ 没有匹配的文件名。")
            return

        stats = {k: 0 for k in self.strict_fields}
        stats.update({k: 0.0 for k in self.fuzzy_fields})

        bad_cases = []

        for fname in common_files:
            p_data = preds[fname]
            g_data = gts[fname]

            file_errors = {}

            # 1. 严格字段
            for field in self.strict_fields:
                p_val = self.normalize(p_data.get(field, ""))
                g_val = self.normalize(g_data.get(field, ""))

                if p_val == g_val:
                    stats[field] += 1
                else:
                    file_errors[field] = {
                        "issue": "Mismatch",
                        "ground_truth": g_data.get(field, ""),
                        "prediction": p_data.get(field, "")
                    }

            # 2. 模糊字段 (经营范围)
            for field in self.fuzzy_fields:
                p_val = self.normalize(p_data.get(field, ""))
                g_val = self.normalize(g_data.get(field, ""))

                sim = self.calc_similarity(p_val, g_val)
                stats[field] += sim

                if sim < SCOPE_THRESHOLD:
                    file_errors[field] = {
                        "issue": f"Low Similarity ({sim:.4f})",
                        "ground_truth": g_data.get(field, ""),  # 这里保存完整文本
                        "prediction": p_data.get(field, "")
                    }

            if file_errors:
                bad_cases.append({
                    "filename": fname,
                    "error_count": len(file_errors),
                    "details": file_errors
                })

        # --- 控制台打印 ---
        print("=" * 65)
        print(f"{'字段名称':<20} | {'指标类型':<10} | {'得分':<10}")
        print("-" * 65)

        for field in self.strict_fields:
            acc = (stats[field] / total_count) * 100
            print(f"{field:<20} | 准确率(Acc) | {acc:6.2f}%")

        print("-" * 65)

        for field in self.fuzzy_fields:
            sim = (stats[field] / total_count) * 100
            print(f"{field:<20} | 相似度(Sim) | {sim:6.2f}")

        print("=" * 65)
        print(f"\n🔍 发现 {len(bad_cases)} 个 Bad Cases。")

        # --- 保存 Bad Cases 到 JSON ---
        try:
            # 按错误数量排序，错误多的排前面
            bad_cases.sort(key=lambda x: x['error_count'], reverse=True)

            with open(self.bad_case_path, 'w', encoding='utf-8') as f:
                json.dump(bad_cases, f, ensure_ascii=False, indent=2)
            print(f"💾 Bad Cases 已保存至: {os.path.abspath(self.bad_case_path)}")

        except Exception as e:
            print(f"❌ 保存 Bad Cases 失败: {e}")

        # --- 控制台简略打印 (前3个) ---
        if bad_cases:
            print("\n----- 前 3 个 Bad Case 预览 -----")
            for case in bad_cases[:3]:
                print(f"\n📄 {case['filename']}:")
                for k, v in case['details'].items():
                    # 控制台打印时截断长文本，保持整洁
                    gt_show = v['ground_truth'][:50] + "..." if len(v['ground_truth']) > 50 else v['ground_truth']
                    pred_show = v['prediction'][:50] + "..." if len(v['prediction']) > 50 else v['prediction']
                    print(f"   ❌ {k} ({v['issue']}):\n      GT:   {gt_show}\n      PRED: {pred_show}")


if __name__ == "__main__":
    StrictEvaluator(PRED_FILE, GT_FILE, BAD_CASE_FILE).run()