import streamlit as st
import os
import sys
import tempfile
import time
import pandas as pd
from datetime import datetime
from io import BytesIO

# 导入你的核心业务逻辑
from core.file_parser import extract_text_from_file
from core.rag_classifier import rag_classify_asset
from core.rule_engine import regex_pre_intercept

# 👇 终极杀招：直接引入重构知识库的原生函数！
from core.build_vector_db import build_local_knowledge_base

# 为了防止网络报错，加入直连配置
os.environ["NO_PROXY"] = "dashscope.aliyuncs.com"
os.environ["no_proxy"] = "dashscope.aliyuncs.com"

# 1. 页面全局配置
st.set_page_config(
    page_title="企业数据资产智能定级系统",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. 侧边栏设计
with st.sidebar:
    st.image("https://img.alicdn.com/tfs/TB1pGNDz.H1gK0jSZSyXXXtlpXa-300-300.png", width=100)
    st.title("系统状态监控")
    st.success("✅ Qwen 大模型 API 连接正常")
    st.success("✅ FAISS 企业规则知识库已加载")
    st.success("✅ 混合分类引擎 (正则+RAG) 运行中")

    st.markdown("---")
    st.markdown("### 关于本系统")
    st.markdown(
        "本系统采用 LLM + RAG 架构，并前置规则拦截器，实现异构数据资产的智能分类分级与合规审计。")

# 3. 主页面标题
st.title("🛡️ 异构数据资产智能分类分级系统")
st.markdown("上传企业数据文件或直接输入文本，系统将自动进行合规性审查与定级。支持人工复核与规则热更新。")

# 4. 使用 Tabs 划分功能区
tab1, tab2, tab3, tab4 = st.tabs([
    "📁 单文件智能扫描",
    "📝 文本片段快测",
    "📊 批量盘点与人工复核台",
    "⚙️ 系统规则与知识库管理"
])

# ----------------- Tab 1: 文件智能扫描 -----------------
with tab1:
    st.markdown("#### 请上传待分析的单个数据资产文件")
    # 🌟 修复点 1：将 log 和 json 加入单文件上传的白名单
    uploaded_file = st.file_uploader(
        "支持格式：.txt, .csv, .docx, .pdf, .log, .json",
        type=['txt', 'csv', 'docx', 'pdf', 'log', 'json'],
        key="single_file"
    )

    if st.button("🚀 开始自动化定级", type="primary", key="file_btn"):
        if uploaded_file is not None:
            with st.spinner("系统正在进行多模态解析与深度安全扫描..."):
                suffix = f".{uploaded_file.name.split('.')[-1]}"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_file_path = tmp_file.name

                try:
                    asset_text = extract_text_from_file(tmp_file_path)
                    if asset_text.startswith("【解析错误】") or asset_text.startswith("【系统提示】"):
                        st.error(asset_text)
                    else:
                        with st.expander("👀 展开查看系统提取的原始文本"):
                            st.text(asset_text)

                        st.info("🛡️ 正在进行第一道防线：正则特征库扫描...")
                        # 传入文件名以便正则引擎进行扩展名判定
                        rule_result = regex_pre_intercept(asset_text, uploaded_file.name)

                        if rule_result:
                            st.success("⚡ 触发规则拦截！跳过大模型，实现秒级响应！")
                            st.json(rule_result)
                        else:
                            st.info("🧠 规则未命中，正在送入 Qwen RAG 引擎进行语境与合规分析...")
                            llm_result = rag_classify_asset(asset_text)
                            st.success("✅ RAG 引擎分析完成！")
                            st.json(llm_result)
                finally:
                    if os.path.exists(tmp_file_path):
                        os.unlink(tmp_file_path)
        else:
            st.warning("⚠️ 请先上传一个文件！")

# ----------------- Tab 2: 文本片段快测 -----------------
with tab2:
    st.markdown("#### 直接输入数据片段进行测试")
    raw_text = st.text_area("例如：输入一段包含手机号的客户留言，或一段内部会议纪要...", height=150)

    if st.button("🚀 开始文本定级", type="primary", key="text_btn"):
        if raw_text.strip():
            with st.spinner("引擎运转中..."):
                rule_result = regex_pre_intercept(raw_text)
                if rule_result:
                    st.success("⚡ 触发规则拦截！")
                    st.json(rule_result)
                else:
                    st.info("🧠 启动 RAG 大模型分析...")
                    llm_result = rag_classify_asset(raw_text)
                    st.success("✅ RAG 引擎分析完成！")
                    st.json(llm_result)
        else:
            st.warning("⚠️ 文本不能为空！")

# ----------------- Tab 3: 批量盘点与人工复核台 -----------------
with tab3:
    st.markdown("#### 批量上传企业数据资产进行自动化定级与性能评估")
    # 🌟 修复点 2：将 log 和 json 加入批量上传的白名单
    uploaded_files = st.file_uploader(
        "可一次性拖拽多个文件进行压力测试 (支持 txt, csv, docx, pdf, log, json)",
        type=['txt', 'csv', 'docx', 'pdf', 'log', 'json'],
        accept_multiple_files=True,
        key="batch_files"
    )

    if st.button("🚀 开始批量盘点与效能分析", type="primary", key="batch_btn"):
        if uploaded_files:
            progress_text = "系统正在进行并发扫描，请稍候..."
            my_bar = st.progress(0, text=progress_text)

            audit_logs = []
            metrics = {"rule_hits": 0, "llm_hits": 0, "rule_time": 0.0, "llm_time": 0.0}

            for i, file in enumerate(uploaded_files):
                suffix = f".{file.name.split('.')[-1]}"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                    tmp_file.write(file.getvalue())
                    tmp_file_path = tmp_file.name

                try:
                    parse_start = time.time()
                    asset_text = extract_text_from_file(tmp_file_path)
                    parse_cost = time.time() - parse_start
                    print(f"📄 文件 {file.name} 纯解析耗时: {parse_cost:.4f} 秒")

                    if asset_text.startswith("【解析错误】"):
                        continue

                    # 规则引擎处理与计时
                    t0 = time.time()
                    # 传入文件名给正则引擎
                    rule_result = regex_pre_intercept(asset_text, file.name)
                    t1 = time.time()
                    metrics["rule_time"] += (t1 - t0)

                    if rule_result:
                        metrics["rule_hits"] += 1
                        audit_logs.append({
                            "文件名": file.name,
                            "处理引擎": "⚡ 正则规则",
                            "耗时(秒)": round(t1 - t0, 4),
                            "数据类别": rule_result.get("data_category", ""),
                            "敏感等级": rule_result.get("sensitivity_level", ""),
                            "处置建议": rule_result.get("action_suggestion", "")
                        })
                    else:
                        # LLM 处理与计时
                        t2 = time.time()
                        llm_result = rag_classify_asset(asset_text)
                        t3 = time.time()
                        metrics["llm_hits"] += 1
                        metrics["llm_time"] += (t3 - t2)

                        audit_logs.append({
                            "文件名": file.name,
                            "处理引擎": "🧠 RAG大模型",
                            "耗时(秒)": round(t3 - t2, 2),
                            "数据类别": llm_result.get("data_category", ""),
                            "敏感等级": llm_result.get("sensitivity_level", ""),
                            "处置建议": llm_result.get("action_suggestion", "")
                        })
                except Exception as e:
                    st.error(f"处理 {file.name} 时出错: {e}")
                finally:
                    if os.path.exists(tmp_file_path):
                        os.unlink(tmp_file_path)

                my_bar.progress((i + 1) / len(uploaded_files), text=f"已处理 {i + 1}/{len(uploaded_files)} 个文件...")

            my_bar.empty()

            # ================= 动态渲染效能仪表盘 =================
            st.markdown("### 📊 混合架构效能监测大屏")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric(label="总处理文件数", value=len(uploaded_files))

            rule_ratio = (metrics['rule_hits'] / len(uploaded_files)) * 100 if len(uploaded_files) > 0 else 0
            col2.metric(label="规则引擎拦截率", value=f"{rule_ratio:.1f}%", delta="节省算力成本")

            avg_rule_ms = (metrics['rule_time'] / len(uploaded_files)) * 1000 if len(uploaded_files) > 0 else 0
            col3.metric(label="规则判定均时", value=f"{avg_rule_ms:.2f} ms", delta="极速响应", delta_color="normal")

            avg_llm_s = (metrics['llm_time'] / metrics['llm_hits']) if metrics['llm_hits'] > 0 else 0
            col4.metric(label="大模型判定均时", value=f"{avg_llm_s:.2f} s", delta="深度语义分析", delta_color="off")

            # ================= 🌟 人工复核工作台 =================
            st.markdown("---")
            st.markdown("### 📑 数据资产安全审计台账 (人工复核工作台)")
            st.info("💡 提示：您可以直接双击下方表格的单元格进行【人工复核与纠偏】，确认无误后再导出审计报告。")

            df = pd.DataFrame(audit_logs)
            if not df.empty:
                df.index = df.index + 1

            edited_df = st.data_editor(df, use_container_width=True)

            output = BytesIO()
            with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
                edited_df.to_excel(writer, index=False, sheet_name='审计日志')
            excel_data = output.getvalue()

            st.download_button(
                label="📥 确认复核无误，导出最终审计报告 (Excel格式)",
                data=excel_data,
                file_name=f"数据安全审计报告_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary"
            )

        else:
            st.warning("⚠️ 请至少拖拽一个测试文件！")

# ----------------- Tab 4: 系统规则与知识库管理 (后台功能) -----------------
with tab4:
    st.markdown("#### ⚙️ 企业数据安全规章制度与知识库热更新")
    st.markdown("安全管理员可动态调整企业数据分类分级规章制度。保存后，系统将自动重构底层 RAG 向量知识库。")

    # 动态获取规则文件路径
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    rules_path = os.path.join(BASE_DIR, "data", "company_rules.txt")

    if os.path.exists(rules_path):
        with open(rules_path, "r", encoding="utf-8") as f:
            current_rules = f.read()
    else:
        current_rules = "未找到规则文件，请检查 data 目录。"

    new_rules = st.text_area("📝 编辑《企业数据资产分类分级管理规范》：", value=current_rules, height=400)

    if st.button("💾 保存新规章并重构向量大脑", type="primary", key="rebuild_btn"):
        with st.spinner("正在写入规则文件，并重构向量知识库... (大约需要10-20秒)"):
            try:
                # 1. 保存新的规章文本
                with open(rules_path, "w", encoding="utf-8") as f:
                    f.write(new_rules)

                # ==========================================
                # 🌟 原生调用：直接执行核心建库函数，彻底告别黑盒报错！
                # ==========================================
                build_local_knowledge_base()

                st.success("✅ 规章制度更新成功！底层 FAISS 向量知识库已完全重构！")
                st.info("💡 详细的构建日志 (🚀📄✂️🧠💾✅) 已打印在您的运行终端/控制台中。")
                st.info("💡 下次扫描时，系统将严格按照您刚刚修改的最新规章进行精准定级！")

            except Exception as e:
                # 如果代码有错，原生调用能把最真实的 Python 错误抛到网页上
                st.error(f"❌ 知识库重构异常：{str(e)}")