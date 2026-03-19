import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings.dashscope import DashScopeEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from dotenv import load_dotenv

# 加载 .env 文件中的 API 密钥
load_dotenv()


def build_local_knowledge_base():
    print("🚀 正在启动企业规章制度向量知识库构建程序...")

    # ==========================================
    # 🌟 核心修复：动态获取项目绝对路径，彻底消灭路径报错
    # __file__ 代表当前脚本的位置，os.path.dirname 向上跳两级获取到项目根目录 bs/
    # ==========================================
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 自动拼接出绝对路径：F:\pythonproject\bs\data\company_rules.txt
    rules_path = os.path.join(BASE_DIR, "data", "company_rules.txt")
    db_path = os.path.join(BASE_DIR, "data", "vector_store")

    # 1. 检查规章文件是否存在
    if not os.path.exists(rules_path):
        print(f"❌ 错误：找不到规章制度文件，尝试寻找的路径为: {rules_path}")
        return

    # 2. 读取最新的规章制度 (使用 TextLoader)
    print("📄 正在读取企业规章制度文本...")
    loader = TextLoader(rules_path, encoding="utf-8")
    documents = loader.load()

    # 3. 文本切分策略
    print("✂️ 正在进行文本切分...")
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=250,
        chunk_overlap=50,
        length_function=len
    )
    docs = text_splitter.split_documents(documents)

    # 4. 调用阿里云 DashScope 将文本转化为向量
    print("🧠 正在调用阿里云 Embedding 模型计算向量...")
    embeddings = DashScopeEmbeddings(model="text-embedding-v3")

    # 5. 构建并保存 FAISS 向量数据库
    print("💾 正在构建 FAISS 本地索引...")
    vectorstore = FAISS.from_documents(docs, embeddings)

    # 如果 data 文件夹不存在则创建
    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    # 覆盖保存到本地的绝对路径
    vectorstore.save_local(db_path)
    print(f"✅ 知识库重构大功告成！全新的向量大脑已保存至 {db_path}")


if __name__ == "__main__":
    build_local_knowledge_base()