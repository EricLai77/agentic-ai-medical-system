import simpy
import random
import numpy as np


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# --- 外部文献支持的参数配置 ---
ARRIVAL_MEAN = 4.1  # 平均 4.1 分钟一人
ATS_PROBABILITIES = [0.01, 0.12, 0.37, 0.40, 0.10] # ATS 1-5 比例
DOC_WAIT_LIMIT = {1: 0, 2: 10, 3: 30, 4: 60, 5: 120} # ATS 绩效阈值 (分钟)
DIAGNOSTIC_TAT_MEAN = 64.6 # BN2 评估基准 (分钟)

PROB_SPECIALIST_NEEDED = 0.25  # 25% 的病人需要专家会诊
CONSULTATION_TIME_MEAN = 120    # 专家到达平均需要 120 分钟 (BN3 的典型表现)


class WaikatoEDSim:
    def __init__(self, env, num_doctors, num_beds, num_specialists):
        self.env = env
        self.doctors = simpy.PriorityResource(env, num_doctors) # ED 医生
        self.beds = simpy.PriorityResource(env, num_beds)      # ED 床位
        self.specialists = simpy.PriorityResource(env, num_specialists) # 专科医生池
        self.audit_log = []
        
    def get_status(self):
        """让 Agent 调用的接口"""
        return {
            "time": self.env.now,
            "doctors_available": self.doctors.count,
            "beds_available": self.beds.count,
            "specialists_available": self.specialists.count
        }

    def patient_process(self, name):
        """
        模拟怀卡托 ED 临床路径（非抢占式优先级版）
        优先级：ATS 1 > 2 > 3 > 4 > 5
        覆盖瓶颈：BN5(床位), BN4(评估), BN2(检查), BN3(会诊)
        """
        arrival_time = self.env.now
        # 1. 随机分配 ATS 等级 (1-5)
        # 这里的 ats_level 直接作为 PriorityResource 的 priority 参数
        ats_level = random.choices([1, 2, 3, 4, 5], weights=ATS_PROBABILITIES)[0]
        
        # --- 步骤 1: 申请床位 (Priority-based Bed Allocation) ---
        # 如果 ATS 1 后到，它会排在队列中所有 ATS 2-5 的病人前面
        with self.beds.request(priority=ats_level) as bed_req:
            yield bed_req #病人首先等床位
            entry_time = self.env.now #病人进入 ED 的时间
            
            # 初始化该患者的审计日志
            p_log = {
                "patient": name,
                "ats": ats_level,
                "arrival_time": round(arrival_time, 2),
                "entry_time": round(entry_time, 2),
                "wait_for_bed": round(entry_time - arrival_time, 2)
            }

            # --- 步骤 2: 申请医生评估 (Priority-based Assessment) ---
            # 同样遵循优先级排队，模拟 BN4 风险
            with self.doctors.request(priority=ats_level) as doc_req:
                yield doc_req
                assessment_start = self.env.now
                wait_for_doc = assessment_start - entry_time
                
                p_log["assessment_start"] = round(assessment_start, 2)
                p_log["wait_time_for_doc"] = round(wait_for_doc, 2)
                
                # 记录是否违反了 ACEM/ATS 的时间标准
                p_log["is_compliance_violation"] = wait_for_doc > DOC_WAIT_LIMIT[ats_level]
                
                # 医生处理时长 (模拟初步诊断)
                yield self.env.timeout(random.normalvariate(20, 5))

            # --- 步骤 3: 辅助检查阶段 (Diagnostic TAT / BN2) ---
            diag_duration = max(10, random.normalvariate(DIAGNOSTIC_TAT_MEAN, 20))
            yield self.env.timeout(diag_duration)
            p_log["diagnostic_tat"] = round(diag_duration, 2)

            # --- 步骤 4: 专科会诊阶段 (Specialist Consultation / BN3) ---
            if random.random() < PROB_SPECIALIST_NEEDED:  # 假设 25% 的急诊病人需要专科会诊
                p_log["needs_specialist"] = True
                consult_request_time = self.env.now
                
                # 请求专科医生 (同样按 ATS 优先级排队)
                with self.specialists.request(priority=ats_level) as spec_req:
                    yield spec_req  # 这里会发生真正的排队竞争
                    
                    spec_arrival_time = self.env.now
                    p_log["specialist_wait_time"] = round(spec_arrival_time - consult_request_time, 2)
                    
                    # 专家进行会诊和决策的时间
                    yield self.env.timeout(random.normalvariate(30, 10))
                
                p_log["consult_decision_time"] = round(self.env.now, 2)
            else:
                p_log["needs_specialist"] = False
                p_log["specialist_wait_time"] = 0

            # --- 步骤 5: 释放资源并离场 ---
            p_log["departure_time"] = round(self.env.now, 2)
            p_log["total_los"] = round(p_log["departure_time"] - arrival_time, 2)
            
            self.audit_log.append(p_log)
            
            
# --- 运行仿真 ---
def run_simulation(duration, doctors=4, beds=40, specialists=2):
    env = simpy.Environment()
    ed = WaikatoEDSim(env, doctors, beds, specialists)

    def generator():
        p_id = 0
        while True:
            yield env.timeout(random.expovariate(1.0 / ARRIVAL_MEAN))
            env.process(ed.patient_process(f"P-{p_id}"))
            p_id += 1

    env.process(generator())
    env.run(until=duration)
    return ed.audit_log

# 模拟 8 小时运作
results = run_simulation(8*60)
print(f"Total Patients Treated: {len(results)}")


# --- 数据分析与可视化 ---
# 不同分诊等级 (ATS) 的等待时间对比
# 将 audit_log 转换为 DataFrame
df = pd.DataFrame(results)

plt.figure(figsize=(10, 6))
# 绘制箱线图，展示 wait_time_for_doc 的分布
sns.boxplot(x='ats', y='wait_time_for_doc', data=df, palette="Set2")
# 添加 ACEM 达标线
for ats, limit in {2: 10, 3: 30, 4: 60, 5: 120}.items():
    plt.hlines(y=limit, xmin=ats-1.4, xmax=ats-0.6, colors='red', linestyles='--')

plt.title("Wait Time for Doctor Assessment by ATS Category")
plt.ylabel("Wait Time (Minutes)")
plt.xlabel("ATS Category (1=Most Urgent)")
plt.show()

# 四大瓶颈耗时占比分析 (Pie Chart)
# 计算所有病人的平均耗时
metrics = {
    'Bed Waiting (BN5)': df['wait_for_bed'].mean(),
    'Doc Assessment (BN4)': df['wait_time_for_doc'].mean(),
    'Diagnostic TAT (BN2)': df['diagnostic_tat'].mean(),
    'Specialist Wait (BN3)': df[df['needs_specialist']==True]['specialist_wait_time'].mean()
}

plt.figure(figsize=(8, 8))
plt.pie(metrics.values(), labels=metrics.keys(), autopct='%1.1f%%', startangle=140, colors=sns.color_palette("pastel"))
plt.title("Average Time Distribution across ED Bottlenecks")
plt.show()

# 24小时资源负荷曲线
# 将到达时间转换为整点
df['hour'] = (df['arrival_time'] // 60).astype(int)
hourly_wait = df.groupby('hour')['wait_time_for_doc'].mean()

plt.figure(figsize=(12, 6))
plt.plot(hourly_wait.index, hourly_wait.values, marker='o', linestyle='-', color='b')
plt.fill_between(hourly_wait.index, hourly_wait.values, alpha=0.2)
plt.title("ED Waiting Time Trend Over 24 Hours")
plt.xlabel("Hour of the Day")
plt.ylabel("Average Wait Time (Min)")
plt.grid(True, alpha=0.3)
plt.show()