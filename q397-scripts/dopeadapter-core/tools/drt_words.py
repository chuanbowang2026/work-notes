"""已知的 DeviceRT 版本字：判卷与探针工具里的唯一一份（只用标准库，板机上随工具一起拷走）。

壳里的 Rust 常量 `crates/backend-dort/src/rules/drt.rs` 的 `KNOWN_DRT_WORDS` 是另一份（Python 工具要在板机上
单独带走，不带 Rust 源码），`tests/test_drt_words.py` 守着两处同值，也守着工具里没有第三份：判卷脚本、探针判卷
与驱动一律从这里取，不自己抄。

版本字的字节序是 `rt 主 << 24 | rt 次 << 16 | ABI 主 << 8 | ABI 次`（PMU 0x258 处的只读寄存器）。已知三个：

- `0x0201_0100`：rt 2.1 / ABI 1.0。更早的一次上板窗口在板上读到过它（当时不在已知集，判 BLOCKED，一个 kernel
  也没发）。固件不由我们换，板上是哪个就用哪个、版本字进证据；kabi 的参数寄存器区在它上面是否被固件改写
  没有实测，步骤 ② 的入口自检（`R_ID` 对不上即陷入，不会静默）就是它的探针；
- `0x0300_0100`：rt 3.0 / ABI 1.0；
- `0x0301_0101`：rt 3.1 / ABI 1.1（第一阶段的几个窗口读到的就是它）。
"""

from __future__ import annotations

KNOWN_DRT_WORDS: tuple[int, ...] = (0x0201_0100, 0x0300_0100, 0x0301_0101)


def decode(word: int) -> str:
    """版本字解码成 `rt 主.次 / ABI 主.次`（与壳里 `DrtVersion` 的 Display 同一个写法）。"""
    rt_major, rt_minor, abi_major, abi_minor = word.to_bytes(4, "big")
    return f"rt {rt_major}.{rt_minor} / ABI {abi_major}.{abi_minor}"


def describe(word: int | None) -> str:
    """给人看的一句话：原始值、解码、是不是已知版本；读不到就写「读不到」。"""
    if word is None:
        return "读不到"
    known = "已知版本" if word in KNOWN_DRT_WORDS else "不在已知集合里"
    return f"0x{word:08x}（{decode(word)}，{known}）"
