import os
import io
import pandas as pd
from docx import Document
import fitz  # 🌟 引入极速解析引擎 PyMuPDF


def extract_text_from_file(file_path: str) -> str:
    """
    智能文件解析器（极速工业版 v3.0）：
    支持 TXT, CSV, Excel, Word, Log, Json 以及基于 PyMuPDF 的极速 PDF 解析。
    """
    if not os.path.exists(file_path):
        return ""

    ext = os.path.splitext(file_path)[-1].lower()

    try:
        # ----------------- 1. 纯文本与日志解析 -----------------
        # 顺便加入了对 .log 和 .json 格式的支持
        if ext in ['.txt', '.log', '.json']:
            # 加入 errors='ignore' 防止部分日志里的乱码导致读取失败
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()

        # ----------------- 2. 表格与数据库导出文件解析 -----------------
        elif ext in ['.csv', '.xlsx', '.xls']:
            text = "【这是一份表格/数据库导出文件】\n"
            df = None

            try:
                df = pd.read_csv(file_path, nrows=3, encoding='utf-8')
            except Exception:
                try:
                    df = pd.read_csv(file_path, nrows=3, encoding='gbk')
                except Exception:
                    try:
                        with open(file_path, 'rb') as f:
                            file_bytes = f.read()
                        try:
                            df = pd.read_excel(io.BytesIO(file_bytes), engine='openpyxl', nrows=3)
                        except Exception:
                            df = pd.read_excel(io.BytesIO(file_bytes), engine='xlrd', nrows=3)
                    except Exception as e:
                        return f"【解析致命错误】表格文件已损坏。错误信息: {str(e)}"

            if df is not None:
                headers = df.columns.astype(str).tolist()
                text += f"字段列名: {', '.join(headers)}\n数据样本:\n"
                for _, row in df.iterrows():
                    row_values = [str(x) for x in row.values]
                    text += f"- {', '.join(row_values)}\n"
                return text

        # ----------------- 3. Word 文档解析 -----------------
        elif ext == '.docx':
            doc = Document(file_path)
            paragraphs = [para.text for para in doc.paragraphs if para.text.strip() != ""]
            return "【这是一份 Word 文档】\n" + "\n".join(paragraphs)

        # ----------------- 4. 🌟 PDF 极速解析 (基于 PyMuPDF) -----------------
        elif ext == '.pdf':
            text = "【这是一份 PDF 文档】\n"
            try:
                # 打开 PDF 文件
                with fitz.open(file_path) as pdf:
                    # 算力保护机制：只提取前 3 页
                    max_pages = min(3, len(pdf))
                    for i in range(max_pages):
                        page = pdf[i]
                        page_text = page.get_text("text")
                        if page_text:
                            text += page_text + "\n"

                    if max_pages < len(pdf):
                        text += "\n...（系统提示：为节省 LLM 算力，已自动截断后续页面内容）"

                if text.strip() == "【这是一份 PDF 文档】":
                    return "【系统提示】该 PDF 可能是扫描件或纯图片。未来可考虑接入 OCR 光学字符识别模块。"
                return text
            except Exception as e:
                return f"【解析错误】读取 PDF 文件 {file_path} 失败: {str(e)}"

        else:
            return f"【系统提示】暂不支持解析此类文件: {ext}"

    except Exception as e:
        return f"【解析错误】读取 {file_path} 失败: {str(e)}"