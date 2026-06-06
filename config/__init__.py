'''
@Project ：SkyEngine
@File    ：__init__.py
@IDE     ：PyCharm
@Author  ：Skyrimforest
@Date    ：2025/11/25 9:32
'''
# 提供全局根路径,提供各个文件夹相对根路径的相对寻址,跨平台
# 从 .env 文件加载环境变量（已设置的系统环境变量不会被覆盖）

import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 加载 .env：项目根目录下的 .env 文件
_env_path = Path(ROOT_DIR) / '.env'
load_dotenv(_env_path, override=False)

# ---------- 路径配置（可通过环境变量覆盖） ----------
# 给出后端路径
BACKEND_DIR = os.getenv('BACKEND_DIR', os.path.join(ROOT_DIR, 'backend'))
BACKEND_ENV_DIR = os.getenv('BACKEND_ENV_DIR', os.path.join(BACKEND_DIR, 'environment'))
BACKEND_DATA_DIR = os.getenv('BACKEND_DATA_DIR', os.path.join(BACKEND_DIR, 'config_set'))

# 给出数据集路径
CONFIG_DIR = os.getenv('CONFIG_DIR', os.path.join(ROOT_DIR, 'config'))
MAP_CONFIG_DIR = os.getenv('MAP_CONFIG_DIR', os.path.join(CONFIG_DIR, 'config_set'))
DATA_DIR = os.getenv('DATA_DIR', os.path.join(ROOT_DIR, 'dataset'))
MAPF_BENCHMARK_DIR = os.getenv('MAPF_BENCHMARK_DIR', os.path.join(DATA_DIR, 'map_dataset/sky_pogema-benchmark-main'))
MAPF_GPT_DIR = os.getenv('MAPF_GPT_DIR', os.path.join(DATA_DIR, 'map_dataset/gpt_eval_config'))

# 给出日志路径
LOG_DIR = os.getenv('LOG_DIR', os.path.join(ROOT_DIR, 'sky_logs'))
TEMP_LOG_DIR = os.path.join(LOG_DIR, 'temp_logs')
BACKEND_LOG_DIR = os.path.join(LOG_DIR, 'backend_logs')
SYSTEM_LOG_DIR = os.path.join(LOG_DIR, 'system_logs')
TEST_LOG_DIR = os.path.join(LOG_DIR, 'test_logs')

CACHE_DIR = os.path.join(LOG_DIR, 'cache')
SVG_DIR = os.path.join(LOG_DIR, 'renders')
ANIMATE_DIR = os.path.join(SVG_DIR, '')
STEPS_DIR = os.path.join(SVG_DIR, 'steps')

METRICS_DIR = os.path.join(LOG_DIR, 'metrics')

# ---------- 运行时配置（从环境变量读取，提供默认值） ----------
DEBUG = os.getenv('SKY_DEBUG', 'false').lower() in ('true', '1', 'yes')
LOG_LEVEL = os.getenv('SKY_LOG_LEVEL', 'INFO')

if __name__ == '__main__':
    print(CONFIG_DIR)
    print(LOG_DIR)