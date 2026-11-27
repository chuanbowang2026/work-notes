# vLLM（dopame）安装与使用说明

## 0\. 先看这里

- 适用：KS1 NPU 机器（x86\_64 Linux，Python 3\.14 或 3\.12）。机器要已装好 NPU 驱动和 `dort` 命令（NPU 机器上在 `/usr/local/bin/dort`）。

- 包只在内网 gitea 上（`gitea.dopamine`，办公网或 VPN 能访问即可），**不在公网**。下载不用登录。

- 现状（2026\-11\-10）：一条 `pip install vllm[dopame]` 在干净的 Python 3\.14 环境里能装齐整条链，工具链自检全过，vLLM 能识别 dope 平台。**通过 pip 装出来的这套还没在板子上从头跑过一次完整推理**，第一批测试就是在验这一步，遇到问题请按第 7 节反馈。

- 板上已判卷合格的组合：Qwen3\-8B（bf16，两芯粒张量并行）。其他模型属于「试试看」。

## 1\. 注册 gitea 源（每台机器、每个用户做一次）

为什么要配：PyPI 上的 vllm 已经到 0\.33\.0（带 CUDA），pip 默认会选它，然后装一大堆 nvidia 包。所以要做两件事：把 gitea 设为主源，并把 vllm 钉在我们的 `0.32.0+dopame`。

```bash
mkdir -p ~/.config/pip
cat > ~/.config/pip/pip.conf <<'EOF'
[global]
index-url = http://gitea.dopamine/api/packages/inference/pypi/simple
extra-index-url = https://download.pytorch.org/whl/cpu https://pypi.org/simple
trusted-host = gitea.dopamine
constraint = ~/.config/pip/constraints.txt
EOF
echo 'vllm==0.32.0+dopame' > ~/.config/pip/constraints.txt
```

说明：

- 三个源各管一块：gitea 上是我们的包（vllm、vllm\-dope、torch\-dope、triton\-dope、dopeadapter、calcc、flag\_gems），download\.pytorch\.org 是 CPU 版 torch，pypi\.org 是其余第三方依赖。

- `trusted-host` 是因为 gitea 走 http，这是正常的。

- 要对整台机器生效，把同样两个文件放到 `/etc/pip.conf` 和 `/etc/pip-constraints.txt`（需要 sudo），并把 `constraint` 改成 `/etc/pip-constraints.txt`。

- 用 uv 的话不需要上面的文件，直接：

```bash
uv pip install "vllm[dopame]==0.32.0+dopame" \
  --index-url http://gitea.dopamine/api/packages/inference/pypi/simple \
  --extra-index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match
```

浏览器看包列表：http://gitea\.dopamine/inference/\-/packages

## 2\. 安装

```bash
python3 -m venv ~/vllm-dopame          # Ubuntu 若报缺 venv：sudo apt install python3.14-venv
source ~/vllm-dopame/bin/activate
pip install -U pip
pip install "vllm[dopame]"
```

装完核对版本（应当正好是这几个）：

```bash
pip list 2>/dev/null | grep -E '^(vllm|vllm-dope|torch|torch-dope|triton|triton-dope|dopeadapter|calcc|flag.gems) '
# vllm 0.32.0+dopame / vllm-dope 0.0.1 / torch 2.13.0+cpu / torch-dope 0.1.0+torch2.13
# triton 3.7.1 / triton-dope 0.2.3 / dopeadapter 0.0.1 / calcc 0.3.0 / flag_gems 5.0.2.post1+dope.8604608d
```

如果看到 vllm 0\.33\.0 或任何 `nvidia-*` 包，说明第 1 节没配上，删掉 venv 重来。

包里已经带好的东西（不用另装、不用设环境变量）：

|包|随包带的|
|---|---|
|dopeadapter|设备层；dort 运行时静态编在里面，没有单独的 libdort\.so|
|torch\-dope|注册 torch 设备 `dope`；带 `libcalblas.so`（calBLAS 预编 kernel）|
|triton\-dope|Triton 的 dope 后端；带锁里钉的 `calcc`、`docc` 可执行文件|
|calcc|Triton 前端（模块 `calcc_triton`，内含 tritonpass）|
|flag\_gems|带 dope 厂商 kernel 的 FlagGems（融合算子用）|
|vllm|0\.32\.0 的 empty 构建（不含 CUDA 内核），`[dopame]` 拉起上面全部|

自检（不碰板子，几秒钟）：

```bash
python -c "import triton_dope.toolchain as t; t.verify(); print('工具链 OK')"
python -c "import torch_dope.calblas as c; print('calBLAS', 'OK' if c.library() else '没加载')"
```

## 3\. 启动 vLLM

### 3\.1 先确认板子没人在用

```bash
dort device                  # 看占用进程
ps aux | grep -E 'llama-server|vllm|podman' | grep -v grep
```

板子被别人占着就换一块，不要抢。

### 3\.2 启动 OpenAI 兼容服务

```bash
export VLLM_PLUGINS=dope
vllm serve /path/to/Qwen3-8B --dtype bfloat16 --port 8000 \
  --additional-config '{"dope": {"backend": "dort", "placement": "tp", "placement_chips": 2,
     "dort": {"board": 0, "board_lock": "/opt/data/locks/board.lock", "allow_pending": true}}}'
```

- `VLLM_PLUGINS=dope` 必须设，否则 vLLM 不加载我们的插件。

- `backend` 必须写（`dort` 是真板，`fake` 是假设备），不写会在启动时直接报错，这是故意的。

- `dort.board` 是板号（第几块卡，从 0 开始）；`board_lock` 写板锁文件的绝对路径，同一时刻只有一个进程能拿到这块板。

- `allow_pending: true`：设备算子路径用到的指令构造目前都处于「编译器收、板上待核」状态，不开它发射会被拒。

- 模型目录是 HuggingFace 原样目录（含 `config.json` 和 safetensors）。FP8 块量化检查点（如 Qwen3\-8B\-FP8）自动识别，不用加 `--quantization`。

单芯粒跑（不做张量并行）：把 `"placement": "tp", "placement_chips": 2` 去掉即可。

### 3\.3 验证

```bash
curl http://localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model": "/path/to/Qwen3-8B", "prompt": "北京是", "max_tokens": 32, "temperature": 0}'
```

判断标准：**能起来不等于成功**，输出要是通顺、正确的文本才算。建议同一个 prompt 用 `temperature: 0` 跑两次，结果应一致。

### 3\.4 Python 里离线用

```python
import os
os.environ["VLLM_PLUGINS"] = "dope"
from vllm import LLM, SamplingParams
llm = LLM(model="/path/to/Qwen3-8B", dtype="bfloat16",
          additional_config={"dope": {"backend": "dort", "placement": "tp", "placement_chips": 2,
                                      "dort": {"board": 0, "board_lock": "/opt/data/locks/board.lock",
                                               "allow_pending": True}}})
print(llm.generate(["北京是"], SamplingParams(max_tokens=32, temperature=0))[0].outputs[0].text)
```

## 4\. 特性与选项

所有选项都写在 `--additional-config` 的 `"dope"` 对象里。写错键名会直接报错，并列出可用的键。

|选项|取值（加粗是缺省）|作用|
|---|---|---|
|`backend`|`dort` / `fake`（必填）|真板 / 假设备|
|`placement`|**`off`** / `tp` / `layers`|单芯粒 / 板内两芯粒张量并行 / 按层分到多颗芯粒|
|`placement_chips`|整数|用几颗芯粒；`tp` 时只能是 2|
|`tp_split`|**`[]`** 或 `mlp`、`o_proj`、`attn`、`lm_head` 的组合|`tp` 时哪些层真正切开（不切的两颗芯粒各算一遍）；切得越多越快|
|`fusion`|**`["rmsnorm","rotary","silu_and_mul"]`** / `[]`|融合算子；`[]` 全关，用于对比数值|
|`graph`|**`off`** / `decode`|解码步录成整图重放，减少发射开销|
|`prepack`|**`linear`** / `off`|线性层权重预打包（Qwen3\-8B 解码约快一倍）|
|`prepack_head`|**`on`** / `off`|词表头也打包|
|`sampling`|**`device`** / `host`|贪心采样在设备上还是主机上取 argmax|
|`random_sampling`|**`host`** / `device`|带温度的随机采样在哪做|
|`moe`|**`route_a`** / `route_b`|MoE 专家计算：逐专家（参照）/ 分组 GEMM（快，FP8 MoE 必须用它）|
|`embed_table`|**`device`** / `host`|词嵌入表放主机可省约 0\.6 GiB 设备内存（Qwen3\-30B\-A3B 需要）|
|`speculative` \+ `drafter`|**`auto`** / `off`；`drafter` 是起草模型目录|给了 `drafter` 自动开 DFlash 投机解码；开着时只收贪心请求|
|`kv_budget`|**`window`** / `profile`|KV 缓存大小按设备窗口算还是用 vLLM 自己的剖析|
|`compile`|**`off`** / `inductor`|vLLM 编译模式；与非空 `tp_split` 不能同开|
|`coverage_report`|文件路径|结束时写一份覆盖账：哪些算子在设备上、哪些回退到 CPU|
|`dort.pool_bytes` / `dort.wait_s` / `dort.journal`|见下|设备池大小、单次发射超时、发射日志目录|

推荐组合：

- Qwen3\-8B 两芯粒、追求速度：

```json
{"dope": {"backend": "dort", "placement": "tp", "placement_chips": 2,
          "tp_split": ["mlp", "o_proj", "attn", "lm_head"], "graph": "decode",
          "dort": {"board": 0, "board_lock": "/opt/data/locks/board.lock", "allow_pending": true}}}
```

- Qwen3\-30B\-A3B（MoE）两芯粒：加 `"moe": "route_b"`、`"embed_table": "host"`。

- 怀疑数值问题时：先加 `"fusion": []`、`"graph": "off"`、`"prepack": "off"` 逐项排查，并开 `coverage_report` 看回退情况。

几点约束：

- KV 块大小缺省 64（不是 vLLM 的 16）；显式给 `--block-size` 要是 16 的倍数，注意力 kernel 只收 16、32、64。

- 开了投机解码时只收 `temperature=0` 的请求；要随机采样请写 `"speculative": "off"`。

- `tp_split` 含 `mlp` 时 `fusion` 里要有 `silu_and_mul`；含 `attn` 时要有 `rmsnorm` 和 `rotary`（缺省都开着）。

选项的完整说明在 vllm\-dope 源码 `vllm_dope/options.py` 的头注里。

## 5\. 运行一个 calbin

calbin 是编好的整模型（`param_blk*.bin` 加每颗 CCU 的 ELF），不经 vLLM，用 `dort calbin run` 直接在板上跑。

### 5\.1 取 calbin

所有可运行的 calbin 在腾讯云 COS（公有读）：https://calbin\-1318886512\.cos\.ap\-beijing\.myqcloud\.com/README\.md

总表里每一行点进去是该目录的 README，列着全部文件的直链；用 `wget` 或 `curl -O` 逐个下载到同一个目录。`vendor/` 是厂商原版，`dopame/` 是我们自己出的。注意 README 里写的芯粒数，要和板子对得上。

### 5\.2 跑

```bash
# 列出包里有哪些子模型（不开板）
dort calbin parse -f ./qwen2.5-0.5b-1chip-128
dort calbin run   -f ./qwen2.5-0.5b-1chip-128          # 不给 -m 就列出模型名后退出

# LLM：prefill 加 decode，共出 16 个 token（-i 选第几块卡）
timeout 600 dort -i 0 calbin run -f ./qwen2.5-0.5b-1chip-128 \
    -m <prefill 子模型名> -d <decode 子模型名> --tokens 9707,11,1879 -s 16

# 单算子包：裸字节输入、裸字节输出
timeout 120 dort -i 0 calbin run -f ./some-op --raw-in in.bin --raw-out out.bin

# 只部署不推理，并打印各段在设备上的实际落点
dort -i 0 calbin run -f ./xxx -m <模型名> --deploy-only --dump-layout
```

常用参数：

|参数|作用|
|---|---|
|`-f, --calbin`|calbin 目录（或打成一个文件的 calbin）|
|`-m, --model`|子模型名；不给就列出全部|
|`-d, --decode-model`|decode 子模型名，`-s` 大于 1 时要|
|`--tokens`|prompt 的 token id，逗号分隔|
|`-s, --steps`|一共出几个 token；1 表示只跑 prefill|
|`--in-tokens` / `--in-positions` / `--out-logits`|张量名，缺省 `inputs[0]` / `inputs[1]` / `outputs[0]`；有的模型叫 `input_ids` / `position_ids`，`[0]` 是名字的一部分不能省|
|`--dump-out DIR`|每步把 logits 原样写进这个目录|
|`--raw-in` / `--raw-out` / `--in-tensor` / `--out-tensor`|裸字节模式（单算子包）|
|`--board-lock` / `--lock-wait`|板锁文件（缺省 `/opt/data/locks/board.lock`）/ 等锁的秒数（缺省 900）|

注意：`dort calbin run` 等待完成时没有超时，**外面一定要套 ****`timeout`**。

## 6\. 常见问题

|现象|处理|
|---|---|
|装出来是 vllm 0\.33\.0、或装了 nvidia 包|第 1 节的 pip\.conf 或 constraints 没生效；用 `pip config list` 检查|
|`additional_config 里没有 'dope' 这一项`|没写 `--additional-config`，或没写 `backend`|
|`ToolchainMissing`|设过 `DOPE_CALCC`、`DOPE_DOCC` 或 `DOPE_TOOLCHAIN_DIR` 指向了别的工具链，`unset` 掉即可用包里自带的|
|要换一份 libcalblas\.so|`export TORCH_DOPE_CALBLAS=/绝对路径/libcalblas.so`，环境变量优先于包里自带的|
|板子卡死（发射一直不返回）|先查有没有别人在用这块板（`dort device`、`ps`），确认没人用再 `dort device reprobe -i <卡号> --yes` 复位，约 100 秒|
|等板锁很久|别人正在用这块板，换一块或等对方结束|

## 7\. 反馈

反馈时请带上：

1. 机器 IP、卡号；

2. `pip list` 中第 2 节列出的那几个包的版本；

3. 完整启动命令（含 `--additional-config`）；

4. 报错前后约 50 行日志；

5. 若是数值问题：prompt、期望输出、实际输出，以及开 `coverage_report` 得到的文件。
