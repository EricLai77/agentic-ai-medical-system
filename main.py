import os
import simpy
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.prebuilt import create_react_agent

import logging
logging.basicConfig(level=logging.INFO)

# 导入你自己的模块
from simulation import Hospital, patient_process
import rag_sys # 包含 build_vector_db
import agent as agent_module
from agent import AnalysisReport

os.environ['ANONYMIZED_TELEMETRY'] = 'False'
os.environ["TOKENIZERS_PARALLELISM"] = "false"
load_dotenv()


sys_prompt = """You are a CLINICAL AUDIT BOT. 
When diagnosing, you MUST use the exact filename provided in the SOURCE_FILE field. DO NOT use external knowledge about ATS times; only use the numbers provided in the [CURRENT CASE DATA] and [OFFICIAL STANDARDS].
# RULES:
1. ALWAYS identify the bottleneck category (BN1, BN2, BN4).
2. If patients are waiting for doctors -> Output "Bottleneck: BN4".
3. If patients are waiting for imaging/TAT -> Output "Bottleneck: BN2".
4. If patients are waiting for beds/admission -> Output "Bottleneck: BN1".
5. NEVER ask the user questions. NEVER say "Would you like me to...".
6. ONLY cite the filename explicitly provided in the [SOURCE] tag of the context.
7. If the context contains specific numbers (like 10 minutes), use them. 
8. DO NOT mention any document names that are not explicitly listed in the context.
# COMPLIANCE RULES (MANDATORY)
1. Every diagnosis must be backed by a specific document.
2. YOU MUST CITE: The exact filename (e.g., ATS_Policy.txt) and the section title (e.g., # 6. BOTTLENECK DIAGNOSTIC PROTOCOL).
3. FORMAT: "Based on [Filename] in [Section Title], the standard is..."
4. If you cannot find a specific filename to cite, you must state that the evidence is missing.
"""

# --- RAG ---
# 构建向量数据库
vector_db, all_documents = rag_sys.build_vector_db() 

def build_react_agent():
    # --- LLM ---
    llm = ChatOpenAI(
        model="glm-5",
        temperature=0,
        openai_api_key=os.getenv("ZHIPUAI_API_KEY"),
        openai_api_base="https://open.bigmodel.cn/api/paas/v4"
    )

    
    #创建Agent工具，传入向量数据库和所有文档
    tools = agent_module.get_tools(vector_db, all_documents)
    
     # --- Agent ---
    react_agent = create_react_agent(
        model=llm,
        tools=tools
    )
    
     # --- 仿真环境添加到agent ---
    # env = simpy.Environment()
    # hospital = Hospital(env, num_doctors=1)
    # react_agent.global_hospital = hospital

    # for i in range(10): 
    #     env.process(patient_process(env, f"P-{i}", hospital))
    # env.step()
    
    structured_llm = llm.with_structured_output(AnalysisReport)
    return react_agent, structured_llm, llm

def run_agent(query: str):
    react_agent, structured_llm, _ = build_react_agent()

    prompt = sys_prompt

    result = react_agent.invoke({
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": query}
        ]
    })

    final_text = result["messages"][-1].content

    print("=" * 50)
    print("LLM 返回的原始内容:")
    print(final_text)
    print("=" * 50)
    
    #structured_output = structured_llm.invoke(final_text)

    return final_text

if __name__ == "__main__":
    
    pass
    
    