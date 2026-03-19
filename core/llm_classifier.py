import os
import json
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field


# 1. 定义数据资产分类分级的标准输出结构（严格对标你的任务要求）
class DataAssetResult(BaseModel):
    data_category: str = Field(description="数据类别，例如：财务数据、人事数据、客户数据、业务数据、公开资料等")
    sensitivity_level: str = Field(description="敏感等级，仅限以下四个选项之一：公开、内部、敏感、机密")
    evidence: str = Field(description="命中依据或证据片段，简述判定的理由（限50字内）")
    action_suggestion: str = Field(description="建议处置措施，例如：无需处理、掩码脱敏、加密存储、严格访问控制等")


def classify_data_asset(asset_text: str):
    """
    接收数据资产文本，调用 Qwen 进行结构化分类分级
    """
    print(f"正在分析数据资产: {asset_text} ...\n")

    # 初始化 Qwen 大模型
    # temperature=0.1 表示我们希望模型输出尽可能稳定、确定，不需要它进行任何创意发散
    chat = ChatTongyi(model="qwen3-max", temperature=0.1)

    # 初始化 JSON 输出解析器
    parser = JsonOutputParser(pydantic_object=DataAssetResult)

    # 2. 构造强大的约束式提示词（Prompt Template）
    template = """
    你是一个专业的企业数据安全与合规专家。请根据以下输入的数据资产描述或片段，对其进行分类分级。

    【判定规则约束】：
    - 涉及身份证、银行卡、密码、核心源码等属于“机密”或“敏感”。
    - 涉及普通员工姓名、工号、内部通知等属于“内部”。
    - 涉及官网宣传语、公开财报等属于“公开”。

    【待分析的数据资产】：
    {asset_text}

    【输出格式要求】：
    {format_instructions}
    请严格按照上述 JSON 格式输出，不要包含任何多余的解释性文字！
    """

    prompt = PromptTemplate(
        template=template,
        input_variables=["asset_text"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )

    # 3. 构建 LangChain 运行链路 (Chain)
    # 将 提示词 -> 大模型 -> 输出解析器 串联起来
    chain = prompt | chat | parser

    try:
        # 执行调用
        result = chain.invoke({"asset_text": asset_text})
        return result
    except Exception as e:
        return {"error": f"解析失败: {str(e)}"}


# 4. 本地测试代码
if __name__ == "__main__":
    # 我们模拟三个不同维度的企业异构数据对象
    test_assets = [
        "数据库字段描述：id_card_num (用户身份证号，明文存储)",
        "企业内部群通知：本周五下午 3:00 在二楼会议室开展端午节工会活动，请各部门派人领取粽子。",
        "核心研发文档片段：基于 Qwen 优化的自动驾驶感知算法 v2.0 源代码，未经授权严禁外传！"
    ]

    for asset in test_assets:
        result = classify_data_asset(asset)
        # 将结构化的字典转换为漂亮的 JSON 格式打印出来
        print(json.dumps(result, ensure_ascii=False, indent=4))
        print("-" * 50)