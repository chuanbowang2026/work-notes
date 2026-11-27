"""K 路：进程内采样的汇总。python3 samp.py <sample 目录> [步数]：按栈的最内若干帧与包含关系统计（每步 ms = 样本数 × 间隔 / 步数）。"""
import json, sys, collections, glob, os
d = sys.argv[1]; steps = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
for path in sorted(glob.glob(os.path.join(d, "sample-*.jsonl"))):
    stacks, samples = {}, []
    for line in open(path):
        x = json.loads(line)
        if isinstance(x, dict):
            stacks[x["id"]] = x["stack"].split("<")
        else:
            samples.append(x)
    if len(samples) < 50:
        continue
    t0, t1 = samples[0][0], samples[-1][0]
    span_ms = (t1 - t0) / 1e6
    n = len(samples)
    per = span_ms / n  # 每个样本代表的 ms
    print(f"== {os.path.basename(path)}：{n} 个样本，{span_ms:.0f} ms，每样本 {per:.3f} ms；按 {steps:g} 步摊")
    incl = collections.Counter(); leaf = collections.Counter(); cls = collections.Counter()
    for _, i in samples:
        st = stacks[i]
        seen = set()
        for fr in st:
            key = fr.rsplit(":", 2)[0].split("/")[-1] + ":" + fr.rsplit(":", 1)[1]
            if key not in seen:
                incl[key] += 1; seen.add(key)
        leaf[st[0]] += 1
        s = "<".join(st)
        if "_graph.py" in s and ":replay" in s:
            c = "图重放"
        elif "engine/core.py" in s and "execute_model" not in s and "sample_tokens" not in s:
            c = "引擎（调度、输出）"
        elif "prepare_inputs" in s or "prepare_attn" in s:
            c = "输入准备"
        elif "build_attn_metadata" in s or "build(" in s and "attn" in s:
            c = "注意力元数据"
        elif "sample_tokens" in s:
            c = "采样与后处理"
        elif "execute_model" in s:
            c = "execute_model 其它"
        else:
            c = "其它"
        cls[c] += 1
    print("  分类（ms/步）：", "；".join(f"{k} {v*per/steps:.2f}" for k, v in cls.most_common()))
    print("  包含（ms/步，前 45）：")
    for k, v in incl.most_common(45):
        print(f"    {v*per/steps:7.2f}  {k}")
    print("  最内帧（前 25）：")
    for k, v in leaf.most_common(25):
        print(f"    {v*per/steps:7.2f}  {k}")
