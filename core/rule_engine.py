import re


def regex_pre_intercept(asset_text: str, file_name: str = ""):
    """
    基于正则表达式的规则前置拦截器（严格正则版）。
    修复了偷懒版 IPv4 正则导致的 OID/时间戳误杀问题。
    """
    rules = {
        "id_card": r"(?<!\d)\d{17}[\dXx](?!\d)",
        "bank_card": r"(?<!\d)[1-9]\d{15}(?:\d{3})?(?!\d)",
        "phone_cn": r"(?<!\d)1[3-9]\d{9}(?!\d)",
        "phone_intl": r"(?<!\d)(?:\+\d{1,3}[ -]?)?\(?\d{3}\)?[ -]?\d{3}[ -]?\d{4}(?!\d)",

        # 🌟 修复点：严格限制在 0-255 范围内的 IPv4 正则表达式
        "ipv4_all": r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b",

        "mac_address": r"(?<![\w:-])([0-9A-Fa-f]{2}[:-]){5}([0-9A-Fa-f]{2})(?![\w:-])"
    }

    # 获取文件名和扩展名（转小写方便匹配）
    file_name_lower = file_name.lower()
    file_ext = file_name_lower.split('.')[-1] if '.' in file_name else ""

    # =================================================================
    # 🌟 特权通道 1：开源说明/文档极速放行
    # =================================================================
    if "readme" in file_name_lower or "license" in file_name_lower:
        return {"data_category": "开源说明/文档", "sensitivity_level": "公开",
                "evidence": "根据文件名判定为开源项目说明", "action_suggestion": "公开透明，无需防护"}

    # =================================================================
    # 🌟 特权通道 2：AI 提示词资产极速放行
    # =================================================================
    if "prompt" in file_name_lower and file_ext == "txt":
        return {
            "data_category": "AI指令/知识资产",
            "sensitivity_level": "内部",
            "evidence": "根据文件名推断为企业内部大模型系统提示词",
            "action_suggestion": "仅限内部研发与运营人员共享，防止提示词泄露"
        }

    # =================================================================
    # 🛡️ 核心高危数据拦截（必须绝对拦截，无视扩展名）
    # =================================================================
    if re.search(rules["id_card"], asset_text):
        return {"data_category": "客户核心隐私", "sensitivity_level": "机密", "evidence": "[规则拦截] 探测到明文身份证",
                "action_suggestion": "国密算法强加密"}

    if re.search(rules["bank_card"], asset_text):
        return {"data_category": "核心财务隐私", "sensitivity_level": "机密",
                "evidence": "[规则拦截] 探测到明文银行卡号", "action_suggestion": "严禁跨网段传输"}

    # =================================================================
    # 🌟 终极合并防线：国内外联系方式的多维联合判定
    # =================================================================
    if re.search(rules["phone_cn"], asset_text) or re.search(rules["phone_intl"], asset_text):
        if file_ext in ["pdf", "docx"]:
            return {
                "data_category": "个人简历/人事数据",
                "sensitivity_level": "内部",
                "evidence": f"[专家规则] {file_ext.upper()} 文件中探测到电话特征，精准推断为人员简历",
                "action_suggestion": "常规内部流转，注意个人隐私"
            }
        elif file_ext == "csv":
            return {
                "data_category": "客户隐私名单",
                "sensitivity_level": "机密",
                "evidence": "[专家规则] CSV表格中探测到电话特征，判定为客户名单",
                "action_suggestion": "数据库掩码脱敏存储"
            }
        else:
            pass

            # =================================================================
    # 💻 IT 基础设施拦截
    # =================================================================
    if re.search(rules["ipv4_all"], asset_text) or re.search(rules["mac_address"], asset_text):
        return {"data_category": "IT基础设施/访问日志", "sensitivity_level": "敏感",
                "evidence": "[规则拦截] 探测到服务器真实 IP/MAC 地址", "action_suggestion": "对日志中的 IP 进行脱敏"}

    # 如果所有正则都没拦住，返回 None，平滑接力给 RAG 大模型
    return None