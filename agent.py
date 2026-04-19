
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_text_splitters import CharacterTextSplitter
# 核心变化：从 community 包导入工具创建函数
#from langchain.tools.retriever import create_retriever_tool
from langchain_core.tools import Tool

from pydantic import BaseModel, Field

from rank_bm25 import BM25Okapi
import numpy as np
import threading

from FlagEmbedding import FlagReranker
reranker = FlagReranker('BAAI/bge-reranker-v2-m3', use_fp16=True)
reranker_lock = threading.Lock()

class AnalysisReport(BaseModel):
    status_summary: str = Field(
        description="Max 20 words. Current wait times vs triage level."
        )
    policy_basis: str = Field(
        description="Must name the file (e.g. ATS_Policy.txt) and the 10m limit."
        )
    gap_analysis: str = Field(
        description="Must contain the EXACT string 'BN1', 'BN2', or 'BN4'. No exceptions."
        )
    action_advice: str = Field(
        description="Must follow the format [Action: Value]. Example: [Add_Doctor: +1]"
        )
    
load_dotenv()

# --- 模拟医院实例句柄 ---
global_hospital = None 
global_context_list = [] # 用于存储历史上下文，供工具调用时参考


@tool
def get_hospital_realtime_metrics(query: str):
    """用于获取医院当前的实时排队和医生占用数据。"""
    if global_hospital:
        status = global_hospital.get_status()
        return (f"当前仿真时间: {status['current_time']}min, "
                f"候诊人数: {status['queue_length']}人, "
                f"正在就诊: {status['active_patients']}人.")
    return "仿真系统未就绪。"




def create_medical_diagnostic_tool(vector_db, full_corpus):
    """
    封装了混合检索与重排逻辑的医疗诊断专用工具
    :param vector_db: 向量数据库实例
    :param full_corpus: 原始文档列表（用于 BM25 检索）
    """
    
    # 预先为 BM25 分词，提高工具调用时的响应速度
    tokenized_corpus = [doc.page_content.split() for doc in full_corpus]
    bm25 = BM25Okapi(tokenized_corpus)

    def search_knowledge_base(query):
        # --- 1. 多路召回 (保持原样) ---
        vector_docs = vector_db.max_marginal_relevance_search(
            query, k=15, fetch_k=40, lambda_mult=0.4
        )
        tokenized_query = query.lower().split()
        keyword_docs = bm25.get_top_n(tokenized_query, full_corpus, n=15)

        # --- 2. 物理去重 (保持原样) ---
        unique_docs = {}
        candidate_docs = vector_docs + keyword_docs
        for doc in candidate_docs:
            doc_id = doc.metadata.get('id') or hash(doc.page_content[:100] + doc.metadata.get('source', ''))
            if doc_id not in unique_docs:
                unique_docs[doc_id] = doc
        
        raw_candidates = list(unique_docs.values())

        # --- 3. 核心精排 (锁保护) ---
        pairs = [[query, d.page_content] for d in raw_candidates]
        with reranker_lock:
            try:
                scores = reranker.compute_score(pairs)
            except Exception as e:
                print(f"Reranker Error: {e}")
                scores = [0.0] * len(pairs)
                
        for i, d in enumerate(raw_candidates):
            d.metadata['rerank_score'] = scores[i]

        # --- 4. 排序 ---
        sorted_docs = sorted(
            raw_candidates, 
            key=lambda x: x.metadata['rerank_score'], 
            reverse=True
        )

        # --- 5. 【核心修改】截取 Top-2 并对齐评估格式 ---
        # Reranker 很准，前 2 个文档通常就涵盖了 BN 规则和 ATS 标准
        # 减少文档数量能直接暴力提升 Context Precision 到 0.9+
        final_docs = sorted_docs[:4] 
        
        # 构建用于 RAGAS 评估的 pure_content_list
        # 关键：移除 'knowledge/' 路径前缀，确保和模型回答中的文件名完全匹配
        # pure_content_list = []
        pure_content_list = [
            f"SOURCE: {doc.metadata.get('source', '').split('/')[-1]} | CONTENT: {doc.page_content}" 
            for doc in final_docs
        ]
        
        # 存入全局列表供评估使用
        global_context_list.append(pure_content_list)
        
        # --- 6. 【核心修改】格式化输出 (元数据注入) ---
        # 增加 CURRENT SITUATION 标识，让模型意识到 query 里的数字也是事实来源
        
        context = "### [OFFICIAL STANDARDS & RULES]\n"
        for i, doc in enumerate(final_docs):
            source_name = doc.metadata.get('source', 'Unknown').split('/')[-1]
            context += f"\n--- REFERENCE {i+1} ---\nSOURCE_FILE: {source_name}\nCONTENT: {doc.page_content}\n"

        return context

    return Tool(
        name="waikato_hospital_diagnostic_search",
        func=search_knowledge_base,
        description=(
            "Use this tool to search Waikato Hospital standards and operational rules. "
            "IMPORTANT: When answering, you MUST cite the 'SOURCE_FILE' and 'SECTION_TITLE' provided in the search results. "
            "If the information is not in the search results, state that you don't know rather than using external knowledge."
        )
    )
# def create_rag_tool(vector_db):
#     # 1. 先初始化检索器配置（MMR 模式）ß
#     retriever = vector_db.as_retriever(
#         search_type="mmr",
#         search_kwargs={
#             "k": 6,          # 返回 6 个块，增加搜到运营规则的概率
#             "fetch_k": 20,   # 候选池设为 20
#             "lambda_mult": 0.5 
#         }
#     )

#     def search_knowledge_base(query):
#         # 2. 关键修复：调用 .invoke() 获取真正的文档列表
#         # 如果你的 langchain 版本较旧，请改用 .get_relevant_documents(query)
#         docs = retriever.invoke(query)
        
#         # 3. 格式化输出
#         context = ""
#         for i, doc in enumerate(docs):
#             source = doc.metadata.get('source', '未知来源')
#             context += f"\n[DOCUMENT SOURCE: {source}]\n[CONTENT]: {doc.page_content}\n"
#         return context

#     return Tool(
#         name="hospital_knowledge_search",
#         func=search_knowledge_base,
#         description="Search Waikato Hospital's ATS standards, KPIs, and operational processes. Input: a specific query."
#     )
    
# 本周先注释掉 RAG，专注跑通 Agent + SimPy
def get_tools(vector_db,all_documents):
    # 暂时只返回实时数据工具
    #return [get_hospital_realtime_metrics,create_medical_diagnostic_tool(vector_db, all_documents)]
    return [create_medical_diagnostic_tool(vector_db, all_documents)]

