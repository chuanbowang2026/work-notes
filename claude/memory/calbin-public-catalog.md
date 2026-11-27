---
name: calbin-public-catalog
description: calbin 公网下载目录（腾讯云 COS），非内网环境下拿可运行 NPU 产物用
metadata:
  node_type: memory
  type: reference
  originSessionId: 151ea686-00ee-4421-b353-f660940a4f8b
  modified: 2026-11-10T03:19:04.413Z
---

`/Users/tremblewang/Code/work/docs/calbin-catalog.md` 是 calbin 公网下载目录的索引：桶 `https://calbin-1318886512.cos.ap-beijing.myqcloud.com/`（腾讯云北京，公有读、私有写、**不能匿名列目录**，所以必须按索引里的路径点 README 拿直链）。

用途：**不在公司内网（11.x 网段）时**也能拿到可运行的 calbin（`param_blk*.bin` + 每颗 CCU 的 ELF）。
- `vendor/` = 厂商（原粒半导体 / hualai）原样产物；`dopame/` = 我们自己用 docc / calBLAS / calDNN 出的，以及在厂商产物上改过的版本。
- 每个目录的 README 记出产日期、出产方、工具链版本（calcc/calcl 或 docc 版本）、芯粒数、全部文件直链 —— 挑产物前先看工具链是否和手头运行时兼容。
- 未收录：只有权重没有程序的部署件，以及缺 ELF 的厂商目录。

和 [[llama-npu-workspace]] 的关系：llama-dope 走自研逐算子路线，这些 calbin 只当**性能对标**和厂商方案参考。
