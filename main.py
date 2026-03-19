import os
import json
import pandas as pd
from datetime import datetime
from core.file_parser import extract_text_from_file
from core.rag_classifier import rag_classify_asset
from core.rule_engine import regex_pre_intercept


def batch_process_directory(directory_path: str):
    print(f"🚀 启动企业数据资产盘点系统（混合架构版）...")
    print(f"📂 正在扫描目录: {directory_path}\n")

    if not os.path.exists(directory_path):
        print("错误：测试文件夹不存在，请检查路径！")
        return

    files = [f for f in os.listdir(directory_path) if os.path.isfile(os.path.join(directory_path, f))]

    # 用于收集审计结果的列表
    audit_logs = []

    for file_name in files:
        file_path = os.path.join(directory_path, file_name)
        print("=" * 60)
        print(f"📄 正在处理文件: {file_name}")

        asset_text = extract_text_from_file(file_path)
        if asset_text.startswith("【解析错误】") or asset_text.startswith("【系统提示】"):
            print(asset_text)
            continue

        print(f"✂️ 成功提取文本，长度 {len(asset_text)} 字符。")

        # 1. 规则引擎拦截
        print("🛡️ 正在进行正则规则扫描...")
        rule_result = regex_pre_intercept(asset_text)

        final_result = None
        hit_type = ""

        if rule_result:
            print("⚡ 触发规则拦截！跳过大模型，秒级输出结果。")
            final_result = rule_result
            hit_type = "规则引擎 (Regex)"
        else:
            # 2. RAG 大模型分析
            print("🧠 规则未命中，送入 RAG 大模型引擎进行深度语义分析...")
            llm_result = rag_classify_asset(asset_text)
            final_result = llm_result
            hit_type = "大模型引擎 (RAG)"

        print("\n✅ 该文件处理完毕，返回结果：")
        print(json.dumps(final_result, ensure_ascii=False, indent=4))
        print("\n")

        # 组装一条审计日志
        audit_logs.append({
            "扫描时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "文件名": file_name,
            "判定引擎": hit_type,
            "数据类别": final_result.get("data_category", "未知"),
            "敏感等级": final_result.get("sensitivity_level", "未知"),
            "命中依据": final_result.get("evidence", "无"),
            "处置建议": final_result.get("action_suggestion", "无")
        })

    # 3. 扫描结束，导出审计报表
    if audit_logs:
        df = pd.DataFrame(audit_logs)
        report_path = f"./data/安全审计报告_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        # 保存为 Excel 文件（需确保已安装 openpyxl： pip install openpyxl）
        df.to_excel(report_path, index=False)
        print(f"🎉 所有文件扫描完成！")
        print(f"📊 本次扫描的结构化【安全审计报告】已生成：{report_path}")


if __name__ == "__main__":
    test_dir = "./data/test_assets"
    batch_process_directory(test_dir)