from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
import os
import re


def build_vector_db():
    # 1. 使用 DirectoryLoader 加载整个文件夹
    # loader_cls=TextLoader 确保它按纯文本读取
    loader = DirectoryLoader('knowledge/', glob="./*.txt", loader_cls=TextLoader)
    raw_documents = loader.load()

    # 2. 文档切分
    # chunk_size 设为 600，确保一个 ATS 等级的描述能完整保留在一个块里
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=150, # 稍微增加重叠，防止 KPI 数字被切断
        separators=["\n## ", "\n### ", "\n\n", "\n", " "]
    )
    documents = text_splitter.split_documents(raw_documents)

    # 元数据处理：为每个文档块添加来源文件名和优先级标签
    
    # 预编译正则，提高效率
    bn_pattern = re.compile(r"\[(BN\d+)\]")
    
    for doc in documents:
        content = doc.page_content
        
        file_name = os.path.basename(doc.metadata['source'])
        # 给运营规则文件极高的权重
        if "Operations_Flow" in file_name or "G24_Guidelines" in file_name:
            doc.metadata['priority'] = "high"
        else:
            doc.metadata['priority'] = "standard"
            
        # 提取 BN 编号作为 Tag
        match = bn_pattern.search(content)
        if match:
            bn_tag = match.group(1) # 得到 "BN4"
            doc.metadata["bn_id"] = bn_tag
            doc.metadata["priority"] = "critical" # 只要带 BN 的通常都是核心规则
    
    
    
    #采用智谱的向量模型进行嵌入
    embeddings = OpenAIEmbeddings(
        model="embedding-3", # 智谱的向量模型名称
        openai_api_key=os.getenv("ZHIPUAI_API_KEY"), 
        openai_api_base="https://open.bigmodel.cn/api/paas/v4"
    )
    # 4. 向量化并持久化存储
    vector_db = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory="./db"  # 存入本地，下次不用重复计算
    )
    print(f"成功加载 {len(documents)} 个文档块到向量数据库。")
    return vector_db,documents