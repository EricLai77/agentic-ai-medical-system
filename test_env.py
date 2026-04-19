import simpy
import langchain
from langchain_chroma import Chroma
print("所有库安装成功，SimPy版本:", simpy.__version__)

# 测试 SimPy 是否能动
def clock(env):
    while True:
        print(f"当前仿真时间: {env.now}")
        yield env.timeout(1)

env = simpy.Environment()
env.process(clock(env))
env.run(until=3)