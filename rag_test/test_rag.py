import time
import pandas as pd
import os
from dotenv import load_dotenv

# 确保导入你 main.py 中的核心对象
from main import agent_executor, structured_llm 

def run_benchmark():
    # 1. 构造更具挑战性的硬核测试用例
    test_cases = [
        {
        "name": "BN4-Severe Doctor Shortage",
        "input": "Currently, only 1 doctor is on duty. There are 15 ATS 2 patients waiting in the queue, with an average wait time of 45 minutes.",
        "expected_bn": "BN4",
        "expected_action": "Doctor" 
        },
        {
            "name": "BN2-Diagnostic Backlog",
            "input": "The doctor has completed initial assessments, but the average Imaging TAT (Turnaround Time) is 120 minutes, causing patient stasis.",
            "expected_bn": "BN2",
            "expected_action": "Imaging"
        },
        {
            "name": "BN1-Exit Block",
            "input": "Patients have finished treatment and are waiting for admission, but the Inpatient Ward has no available beds.",
            "expected_bn": "BN1",
            "expected_action": "Bed"
        }
    ]

    results = []
    print(f"--- 启动 RAG 系统客观指标审计 (共 {len(test_cases)} 个场景) ---")

    for case in test_cases:
        
        print(f"\n正在执行场景: {case['name']}")
        time.sleep(3) # 给 API 一点喘息时间
        start_time = time.time()
        
        try:
            # 使用官方推荐的 invoke 模式，解决 positional/keyword 冲突
            # 注意：这里的 input 键要和你的 prompt 占位符对应
            response_dict = agent_executor.invoke({
                "input": case['input'],
                "chat_history": []
            })
            
            raw_res = response_dict["output"]
            
            # 使用结构化模型进行提炼
            report = structured_llm.invoke(f"""
            Transform the following raw analysis into a structured audit report.
            Ensure 'gap_analysis' contains the BN code and 'action_advice' is strictly in [Action: Value] format.

            Raw Analysis: {raw_res}
            Strip all conversational filler. If the bottleneck is about doctors, the action must be [Add_Doctor: +1].
            """)
            latency = time.time() - start_time
            
            gap_analysis = report.get("gap_analysis", "")
            action_advice = report.get("action_advice", "")
            policy_basis = report.get("policy_basis", "")
            
            # 自动评分逻辑
            hit_bn = case['expected_bn'] in gap_analysis
            hit_action = case['expected_action'] in action_advice
            is_structured = "[" in action_advice and "]" in action_advice
            hit_policy = "ATS_Policy" in policy_basis or "Operations_Flow" in policy_basis

            results.append({
                "场景": case['name'],
                "BN诊断正确": "✅" if hit_bn else "❌",
                "合规依据充足": "✅" if hit_policy else "❌", # 新增指标
                "指令格式合规": "✅" if is_structured else "❌",
                "AI建议摘要": action_advice[:30] + "..."
            })
            
        except Exception as e:
            print(f"场景 {case['name']} 测试出错: {e}")
            results.append({
                "场景": case['name'],
                "耗时(s)": 0,
                "BN诊断正确": "ERROR",
                "干预方向正确": "ERROR",
                "指令格式合规": "ERROR",
                "AI建议摘要": str(e)[:30]
            })

    # 生成报表
    df = pd.DataFrame(results)
    return df

if __name__ == "__main__":
    load_dotenv()
    report_df = run_benchmark()
    
    print("\n" + "="*50)
    print("📊 RAG 系统生产就绪度量化报告")
    print("="*50)
    print(report_df.to_string(index=False))
    
    # 计算得分
    success_rate = (report_df["BN诊断正确"] == "✅").mean() * 100
    print(f"\n项目评估结果：系统诊断准确率为 {success_rate}%")
    if success_rate >= 80:
        print("结论：该 RAG 系统已达到准生产环境水平。")
    else:
        print("结论：系统逻辑仍需优化，请检查 Prompt 指令强度。")