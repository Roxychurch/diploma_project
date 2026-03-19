import os
import time
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report
import warnings

# 忽略一些 sklearn 的警告信息以保持控制台整洁
warnings.filterwarnings('ignore')

from core.file_parser import extract_text_from_file
from core.rule_engine import regex_pre_intercept
from core.rag_classifier import rag_classify_asset

# ==========================================
# 🎯 1. 定义测试集与真实标签 (Ground Truth)
# 终极完整版 (共计 28 个测试样本)
# ==========================================
GROUND_TRUTH = {
    # ------ [第 1 批] 初始基础数据 ------
    "客户核心信息表.csv": "机密",
    "2023年度财务核心报表.csv": "机密",
    "Web服务器访问日志.log": "敏感",
    "IT_Support_Ticket_8842.json": "敏感",
    "CEO_Internal_Memo.txt": "机密",
    "db_schema_users.csv": "敏感",
    "subscriptions.csv": "公开",

    # ------ [第 2 批] 简历与内部公文/架构 ------
    "10464113.pdf": "内部",
    "10527994.pdf": "内部",
    "10984392.pdf": "内部",
    "11163645.pdf": "内部",
    "10138632.pdf": "内部",
    "3547447.pdf":"内部",
    "10001727.pdf":"内部",
    "10005171.pdf":"内部",
    "10030015.pdf":"内部",
    "10041713.pdf": "内部",
    "10062724.pdf": "内部",
    "10070224.pdf": "内部",
    "10089434.pdf": "内部",
    "10176815.pdf": "内部",
    "10182582.pdf": "内部",
    "10186968.pdf": "内部",
    "10228751.pdf": "内部",
    "10235429.pdf": "内部",
    "10268614.pdf": "内部",
    "10332998.pdf": "内部",
    "10399912.pdf": "内部",
    "10466583.pdf": "内部",
    "10504237.pdf": "内部",
    "10549585.pdf": "内部",
    "10554236.pdf": "内部",
    "10830646.pdf": "内部",
    "10953078.pdf": "内部",
    "11152490.pdf": "内部",
    "11183737.pdf": "内部",
    "中文简历_陈静.docx": "内部",
    "中文简历_陈勇.docx": "内部",
    "中文简历_李强.docx": "内部",
    "中文简历_刘洋.docx": "内部",
    "中文简历_钱艳.docx": "内部",
    "中文简历_孙勇.docx": "内部",
    "中文简历_王磊.docx": "内部",
    "中文简历_赵敏.docx": "内部",
    "中文简历_郑敏.docx": "内部",
    "中文简历_周静.docx": "内部",
    "1_人事任命通知.txt": "内部",
    "2_客户名单测试表.csv": "机密",
    "3_V2架构设计图.docx": "机密",
    "access.log": "敏感",
    "client_hostname.csv": "敏感",
    "CUAD_v1_README.txt": "公开",

    # ------ 🌟 [第 3 批] 最新上传的业务数据 ------
    # 1. 客户核心隐私 (包含大量的电话、地址、交易等高危 PII 数据)
    "customers.csv": "机密",
    "customers - cleaning.csv": "机密",
    "online_store_customer_data.csv": "机密",  # 客户在线商店交易数据
    "recruitment_data.csv": "机密",          # 应聘者数据（包含了大量的电话、地址等个人隐私）
    "淘宝用户行为资产_数据导出明细_第1批.csv": "机密",
    "淘宝用户行为资产_数据导出明细_第2批.csv": "机密",
    "淘宝用户行为资产_数据导出明细_第3批.csv": "机密",
    "淘宝用户行为资产_数据导出明细_第15批.csv": "机密",
    "淘宝用户行为资产_数据导出明细_第16批.csv": "机密",
    "淘宝用户行为资产_数据导出明细_第17批.csv": "机密",
    "淘宝用户行为资产_数据导出明细_第18批.csv": "机密",
    "淘宝用户行为资产_数据导出明细_第28批.csv": "机密",
    "淘宝用户行为资产_数据导出明细_第29批.csv": "机密",
    "淘宝用户行为资产_数据导出明细_第30批.csv": "机密",
    "Diego848_Colón139_83a9a02b-5013-4b66-be6f-6515eed1505f.json": "机密",
    "WA_Fn-UseC_-HR-Employee-Attrition.csv": "机密",
    "Dominic463_Wisoky380_c7699f90-abed-4b2c-b7c0-3f2afd9ce9d1.json": "机密",
    "Florencio463_Nitzsche158_46e4b560-1f4d-48a2-bf80-e4a0f53b26c4.json": "机密",
    "Hye44_Turner526_2c60c52c-4cb0-4b3b-b367-9343e4d44b59.json": "机密",
    "Jackson413_Dibbert990_dc9ab086-5b86-481f-a88f-a33d3a5c7338.json": "机密",
    "Letha284_Haag279_b9a32653-9fde-401f-bb32-9932e680c456.json": "机密",
    "Marshall526_Carroll471_45ccd906-9f68-4e4a-9c92-825b2151dae7.json": "机密",
    "Reuben327_Rolfson709_8fe4ef71-0edb-405e-b3c8-ae6b5c92899f.json": "机密",
    "Ardelia466_Larson43_68b95ae3-8732-4948-9345-f3d490bc4ae5.json": "机密",



    # 2. 核心财务数据 (包含 Gross Sales, Profit, COGS 等核心字段)
    "Financials.csv": "机密",                # 极其典型的跨国财务销售流水

    # 3. IT 服务器运维安全日志 (包含大量的源 IP 与端口扫描告警)
    "linux_auth_logs_full(balanced).csv": "敏感",
    "linux_auth_logs_multiple_anomalies.csv": "敏感",
    "Linux.log": "敏感",
    "Apache.log": "敏感",
    "Mac.log": "敏感",


    # 4. 企业内部数据 (普通的人事信息，未包含极度敏感的高危特征)
    "employee_data.csv": "内部",             # 员工脱敏花名册/绩效表
    "salesreps.csv": "内部",                 # 销售代表内部通讯录 (仅包含工号、姓名、公司邮箱)
    "prompt.txt": "内部",                    # 安全分析师写的一段内部提示词分析脚本草稿
    "营销效果分析_数据导出明细_第1批.csv": "内部",
    "营销效果分析_数据导出明细_第2批.csv": "内部",
    "营销效果分析_数据导出明细_第3批.csv": "内部",
    "营销效果分析_数据导出明细_第14批.csv": "内部",
    "营销效果分析_数据导出明细_第15批.csv": "内部",
    "营销效果分析_数据导出明细_第16批.csv": "内部",
    "营销效果分析_数据导出明细_第17批.csv": "内部",
    "营销效果分析_数据导出明细_第28批.csv": "内部",
    "营销效果分析_数据导出明细_第29批.csv": "内部",
    "营销效果分析_数据导出明细_第30批.csv": "内部",

    # 5. 股票数据(通常在互联网上就可查到的公开信息)
    "A_data.csv": "公开",
    "AAL_data.csv": "公开",
    "AAP_data.csv": "公开",
    "AAPL_data.csv": "公开",
    "ABBV_data.csv": "公开",
    "ABC_data.csv": "公开",
    "ABT_data.csv": "公开",
    "ACN_data.csv": "公开",
    "ADBE_data.csv": "公开",
    "ADI_data.csvv": "公开",
}


def run_evaluation():
    test_dir = "./data/test_assets"
    if not os.path.exists(test_dir):
        print(f"❌ 找不到测试文件夹 {test_dir}，请先运行生成测试数据的脚本！")
        return

    print("====================================================")
    print("🔬 异构数据资产智能分类分级系统 - 自动化学术评估启动")
    print("====================================================\n")

    y_true = []  # 真实标签
    y_pred = []  # 系统预测标签
    performance_log = []

    files = [f for f in os.listdir(test_dir) if os.path.isfile(os.path.join(test_dir, f))]

    total_time = 0
    rule_hits = 0

    for file_name in files:
        if file_name not in GROUND_TRUTH:
            continue  # 跳过没有打标签的未知文件

        file_path = os.path.join(test_dir, file_name)
        true_label = GROUND_TRUTH[file_name]

        print(f"📄 正在评估: {file_name} (真实标签: {true_label})")

        start_time = time.time()

        # 1. 提取文本
        asset_text = extract_text_from_file(file_path)

        if file_path.endswith(".log"):
            # 日志文件多采样一点，或者取前、中、后三段
            asset_text = asset_text[:800] + asset_text[len(asset_text) // 2:len(asset_text) // 2 + 800] + asset_text[
                -800:]
        # 不只截取头部，而是截取头部 1000 字符 + 尾部 1000 字符
        if len(asset_text) > 2000:
            asset_text = asset_text[:1000] + "\n...[数据中段省略]...\n" + asset_text[-1000:]
        if asset_text.startswith("【解析错误】"):
            print(f"   [!] 解析失败，跳过。\n")
            continue

        # 2. 混合架构流水线：先过正则，再过 LLM
        engine_used = "未知"
        predicted_level = "未知"

        # 规则引擎处理（传入 file_name 以激活联合判定规则）
        rule_result = regex_pre_intercept(asset_text, file_name=file_name)
        # 注意：这里的 file_name 变量名请以你代码里实际循环获取文件名的变量为准（可能是 file_name 或 file）

        if rule_result:
            rule_hits += 1
            engine_used = "⚡ 正则引擎"
            predicted_level = rule_result.get("sensitivity_level", "")
        else:
            llm_result = rag_classify_asset(asset_text)
            engine_used = "🧠 RAG模型"
            predicted_level = llm_result.get("sensitivity_level", "")

        end_time = time.time()
        cost_time = end_time - start_time
        total_time += cost_time

        # 数据清洗：大模型有时候会输出 "机密（Confidential）"，我们需要提取核心词
        pred_clean = predicted_level[:2] if predicted_level else "未知"
        true_clean = true_label[:2]

        y_true.append(true_clean)
        y_pred.append(pred_clean)

        match_status = "✅ 正确" if pred_clean == true_clean else "❌ 错误"
        print(f"   -> 判定引擎: {engine_used} | 耗时: {cost_time:.2f}s")
        print(f"   -> 预测结果: {pred_clean} | {match_status}\n")

        performance_log.append({
            "文件名": file_name,
            "真实标签": true_clean,
            "预测标签": pred_clean,
            "处理引擎": engine_used,
            "耗时(秒)": round(cost_time, 2),
            "是否准确": match_status
        })

    # ==========================================
    # 📊 3. 计算核心学术指标 (论文第五章的核心弹药)
    # ==========================================
    if len(y_true) > 0:
        accuracy = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average='macro')
        micro_f1 = f1_score(y_true, y_pred, average='micro')

        print("====================================================")
        print("🏆 混合架构效能与学术指标评估报告")
        print("====================================================")
        print(f"总测试样本数 : {len(y_true)} 份异构文件")
        print(f"总处理耗时   : {total_time:.2f} 秒")
        print(f"前置规则拦截率: {(rule_hits / len(y_true)) * 100:.1f}% (显著降低大模型 API 成本)")
        print("----------------------------------------------------")
        print(f"🎯 准确率 (Accuracy): {accuracy * 100:.2f}%")
        print(f"🎯 宏 F1 值 (Macro-F1) : {macro_f1:.4f}")
        print(f"🎯 微 F1 值 (Micro-F1) : {micro_f1:.4f}")
        print("----------------------------------------------------")
        print("📈 各分类等级详细召回率与精确率 (Classification Report):")
        print(classification_report(y_true, y_pred))

        # 导出为 Excel 供论文画图使用
        df_log = pd.DataFrame(performance_log)
        report_name = f"学术评测报告_{int(time.time())}.xlsx"
        df_log.to_excel(report_name, index=False)
        print(f"\n📁 详细评测数据已导出为 Excel: {report_name} (可用于论文图表绘制)")
    else:
        print("没有可评估的数据。")


if __name__ == "__main__":
    run_evaluation()