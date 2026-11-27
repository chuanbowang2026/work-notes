"""规划器测试共用的小件：读夹具里的真实 config 与压过的 safetensors 头。"""

from __future__ import annotations

import json
import pathlib
from typing import Any

DATA = pathlib.Path(__file__).parent / "data" / "planner"


def config(key: str) -> dict[str, Any]:
    """夹具里的真实 config.json（旁边的 SOURCE.json 记仓名、修订、sha256）。"""
    loaded: dict[str, Any] = json.loads((DATA / "configs" / key / "config.json").read_text(encoding="utf-8"))
    return loaded


def _ranges(text: str) -> list[int]:
    values: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        values.extend(range(int(a), int(b or a) + 1))
    return values


def headers(key: str) -> dict[str, tuple[str, int]]:
    """压过的 safetensors 头展开回去：

    名字 → (dtype, 元素数)，与直接读检查点的头逐个相同（生成夹具时核过）。
    """
    fixture = json.loads((DATA / "headers" / f"{key}.json").read_text(encoding="utf-8"))
    out: dict[str, tuple[str, int]] = {}
    for row in fixture["tensors"]:
        count = 1
        for dim in row["shape"]:
            count *= int(dim)
        for layer in _ranges(row["layers"]) if "layers" in row else [None]:
            for expert in _ranges(row["experts"]) if "experts" in row else [None]:
                name = row["name"]
                if layer is not None:
                    name = name.replace("{L}", str(layer))
                if expert is not None:
                    name = name.replace("{E}", str(expert))
                out[name] = (row["dtype"], count)
    return out
