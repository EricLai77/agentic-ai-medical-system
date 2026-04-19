import os
import json
from ragas import evaluate
from datasets import Dataset
import time
from main import run_agent
import agent as agent_module

from openai import OpenAI
from ragas.llms import llm_factory
from ragas.embeddings import embedding_factory
from ragas.metrics import (
    Faithfulness, 
    ContextPrecision, 
    ContextRecall, 
    AnswerRelevancy
)
from ragas.llms import LangchainLLMWrapper
from langchain_openai import OpenAIEmbeddings,ChatOpenAI
from ragas.embeddings import LangchainEmbeddingsWrapper

eval_llm = ChatOpenAI(model="gpt-4o", temperature=0,max_tokens=4096, openai_api_key=os.getenv("OPENAI_API_KEY"), openai_api_base="https://api.openai.com/v1")
eval_embeddings = OpenAIEmbeddings(
    model="text-embedding-ada-002",
    chunk_size=1000  # ✅ langchain 版本支持这个参数
)
# 使用 Ragas 包装器
wrapped_eval_llm = LangchainLLMWrapper(eval_llm)
wrapped_eval_embeddings = LangchainEmbeddingsWrapper(eval_embeddings)

# 注意：RAGAS 需要一个评委 LLM，通常用 GPT-4 或类似强度的模型
# 智谱环境下，你可以配置 OpenAI 兼容的客户端
def run_ragas_evaluation(results_list):
    """
    results_list 是一个包含 question, answer, contexts, ground_truth 的列表
    """
    #print("Pre-processing data for RAGAS evaluation...")
    #print(results_list)
    # 转换为 RAGAS 要求的格式
    data = {
        "question": [r['question'] for r in results_list],
        "answer": [r['answer'] for r in results_list],
        "contexts": [r['contexts'] for r in results_list],
        "ground_truth": [r['ground_truth'] for r in results_list]
    }
    
    dataset = Dataset.from_dict(data)
    
    
    
    
    # 使用 AnswerRelevancy 时需要实例化
    m_faithfulness = Faithfulness(llm=wrapped_eval_llm)
    m_context_precision = ContextPrecision(llm=wrapped_eval_llm)
    m_context_recall = ContextRecall(llm=wrapped_eval_llm)
    m_answer_relevancy = AnswerRelevancy(llm=wrapped_eval_llm, embeddings=wrapped_eval_embeddings)
    print("Checking data for contexts")
    print(all_eval_data[0]['contexts'])
    # 执行评估
    score = evaluate(
        dataset,
        metrics=[
            m_faithfulness,
            m_answer_relevancy,
            m_context_precision,
            m_context_recall
        ],
        # 💡 技巧：在这里也传一遍，可以作为兜底
        llm=wrapped_eval_llm,
        embeddings=wrapped_eval_embeddings
    )
    
    # 打印最终得分表
    print("\n--- RAGAS 客观性能评估报告 ---")
    print(score)
    return score.to_pandas()

# 示例：保存报告供论文绘图使用
# df_report = run_ragas_evaluation(final_results)
# df_report.to_csv("Dissertation_RAG_Evaluation.csv")




if __name__ == "__main__":
    # 这里可以直接调用 run_ragas_evaluation()，传入之前测试得到的结果列表
    with open("./rag_test/rag_test_results/ragas_test_data.json", "r") as f:
        test_results = json.load(f)
   
    # final_answer = run_agent(test_results[0]['question'])
    # print("final_answer:", final_answer)
    # print("context:", agent_module.global_context_list[0])
    
    
    all_eval_data = []
    
    
    for idx, r in enumerate(test_results):
        
        question = test_results[idx]['question']
        final_answer = run_agent(question)
        if agent_module.global_context_list:
            current_context = agent_module.global_context_list[-1] 
        else:
            current_context = []
        #切换一下
        if isinstance(current_context, list):
            context = []
            for c in current_context:
                if hasattr(c, 'page_content'):
                    # 如果是 LangChain Document 对象
                    context.append(c.page_content)
                else:
                    # 如果已经是字符串或其他
                    context.append(str(c))
        else:
            # 单个对象处理
            context = [current_context.page_content] if hasattr(current_context, 'page_content') else [str(current_context)]
        ground_truth = test_results[idx]['ground_truth']
        
        all_eval_data.append({
            "question": question,
            "answer": str(final_answer),
            "contexts": context,
            "ground_truth": ground_truth
        })
        time.sleep(2)
        
    
    #开始评估
    print("Starting RAGAS evaluation...")
    results_list = []
    df_report = run_ragas_evaluation(all_eval_data)  
    df_report.to_csv("Dissertation_RAG_Evaluation14.csv", index=False)
    print("评估完成，报告已保存至 Dissertation_RAG_Evaluation14.csv")
     