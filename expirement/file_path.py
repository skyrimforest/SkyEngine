'''
@Project ：SkyEngine 
@File    ：file_path.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/30 20:28
'''

# 获取相对路径
import os

# 1. 获取当前文件（file_path.py）的绝对路径
current_file_path = os.path.abspath(__file__)
# 2. 从文件绝对路径中提取所在目录（这是核心基准目录）
EXP_BASE = os.path.dirname(current_file_path)

# 3. 基于当前文件所在目录，拼接后续路径
EXP_DATA_BASE = os.path.join(EXP_BASE, 'data')

PRE_EXP_RESULTS_BASE = os.path.join(EXP_DATA_BASE, 'results')
PRE_EXP_INSTANCES_BASE = os.path.join(EXP_DATA_BASE, 'instances')

if __name__ == '__main__':
    # 测试输出：验证路径是否正确（可选）
    print(f"当前文件路径：{current_file_path}")
    print(f"基准目录（EXP_BASE）：{EXP_BASE}")
    print(f"数据目录（EXP_DATA_BASE）：{EXP_DATA_BASE}")
    print(f"结果目录（PRE_EXP_RESULTS_BASE）：{PRE_EXP_RESULTS_BASE}")
