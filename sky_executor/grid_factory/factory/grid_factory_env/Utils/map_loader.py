import yaml

from pogema_toolbox.registry import ToolboxRegistry
import config
from pathlib import Path

# 禁用 ToolboxRegistry 日志输出
ToolboxRegistry.setup_logger(level="CRITICAL", sink=None)


def register_maps():
    ToolboxRegistry._maps = {}
    for maps_file in Path(config.MAPF_GPT_DIR).rglob("maps.yaml"):
        with open(maps_file, "r") as f:
            maps = yaml.safe_load(f)
        ToolboxRegistry.register_maps(maps)


# def get_maps(self):
#     res = ToolboxRegistry.get_maps()
#     map_name = []
#     for _map in res:
#         map_name.append(_map)
#     return map_name
