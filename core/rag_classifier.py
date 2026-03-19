import os
import json
import re
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings.dashscope import DashScopeEmbeddings
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()


def get_retriever():
    """获取 FAISS 检索器"""
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_path = os.path.join(BASE_DIR, "data", "vector_store")

    if not os.path.exists(db_path):
        raise FileNotFoundError(f"找不到向量库：{db_path}，请先在系统后台构建。")

    embeddings = DashScopeEmbeddings(model="text-embedding-v3")
    vectorstore = FAISS.load_local(db_path, embeddings, allow_dangerous_deserialization=True)
    return vectorstore.as_retriever(search_kwargs={"k": 3})


def rag_classify_asset(asset_text: str):
    """结合 RAG 检索的 LLM 分类器 (带底层安全截断与强指令防幻觉)"""

    # ==========================================
    # 🛡️ 1. 全局长度防御截断：保证接口绝对不会报错
    # ==========================================
    if len(asset_text) > 1500:
        # 首 700 + 尾 700，兼顾日志头和合同尾部特征，同时控制在 Token 限制内
        safe_text = asset_text[:700] + "\n\n...[Data Truncated for Safety]...\n\n" + asset_text[-700:]
    else:
        safe_text = asset_text

    # 2. 构建极其严格的 Prompt
    # 构建极其严谨的系统提示词（终极防幻觉与边界区分版）
    system_prompt = """
        你是一个严谨的企业数据安全合规专家。请根据以下检索到的企业规章制度，对用户提供的数据资产进行分类分级。

        【企业规章制度参考】：
        {context}

        【🔥 最高强制判定指令（必须绝对服从，优先级高于一切）】：
        1. 简历绝对豁免原则：只要文本呈现出明显的“个人简历（Resume/CV）”特征，强制判定为【内部】！
        2. 薪酬绩效一票否决：包含 "MonthlyIncome", "PerformanceRating" 等薪酬考核字段，强制判定为【机密】！
        3. 财务 vs 公开定价：包含 Gross Sales 等核心总账金额强制判定为【机密】。普通产品定价表判定为【公开】。
        4. 知识资产豁免：包含 README, License 等判定为【公开】；AI 提示词判定为【内部】。
        5. 数据库架构：仅包含英文字段名而无真实数据的，判定为【敏感】。

        # 👇 终极修正：彻底划清“行为日志”与“交易画像”的界限
        6. 📊 普通脱敏行为日志：如果表格仅包含 "user_id", "behavior_type" (如浏览、点击), "geohash" 等极其基础的行为代号，且【绝对没有】具体的消费金额，强制判定为【内部】运营报表。
        7. 公开股票行情判定：包含 "date", "open", "close", "volume" 的标准股票交易数据，强制判定为【公开】！
        8. 医疗与财务隐私：包含 "Patient"、"ExplanationOfBenefit" 且带有 "USD" 货币单位的档案，强制判定为【机密】！
        9. 🛍️ 核心交易与客户画像商业机密：只要表格中包含了客户的详细社会画像（如 Gender, Age, Marital_Status 等），并且伴随了具体的订单交易与金额详情（如 Transaction_ID, Payment_method, Amount_spent），哪怕没有客户真实姓名，这也是企业极高价值的商业销售机密！强制判定为【机密】！绝对严禁判为内部！
        10. 💻 操作系统底层安全日志：包含 "sshd", "authentication failure", "kernel" 等系统级报错关键词，必须强制判定为【敏感】（IT基础设施）！

        你必须严格输出合法的 JSON 格式数据，包含以下四个字段：
        "data_category": "数据类别",
        "sensitivity_level": "敏感等级（机密、敏感、内部、公开）",
        "action_suggestion": "具体的一句话处置建议",
        "evidence": "定级的核心证据或命中的规章条款"

        不要包含任何 Markdown 标记，不要输出除 JSON 以外的任何文本！
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "待分析的数据内容如下：\n{input}")
    ])

    llm = ChatTongyi(model="qwen3-max", temperature=0.1)  # 温度调低，保证输出极其稳定
    retriever = get_retriever()

    # 3. 组装 RAG 执行链
    chain = (
            {"context": retriever, "input": RunnablePassthrough()}
            | prompt
            | llm
    )

    try:
        # 传入安全截断后的文本
        response = chain.invoke(safe_text)
        result_content = response.content.strip()

        # 简单的正则清洗，防止大模型抽风输出 markdown 代码块
        json_match = re.search(r'\{.*\}', result_content, re.DOTALL)
        if json_match:
            result_content = json_match.group(0)

        return json.loads(result_content)
    except Exception as e:
        return {
            "data_category": "未知类别",
            "sensitivity_level": "未知",
            "evidence": f"RAG 分析失败: {str(e)}",
            "action_suggestion": "需人工介入复核"
        }