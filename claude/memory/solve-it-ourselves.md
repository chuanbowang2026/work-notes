---
name: solve-it-ourselves
description: KS1 是从零搭的栈，编译器/汇编/ISA 层的问题优先自己动手解决，不要默认去问同事
metadata:
  node_type: memory
  type: feedback
  originSessionId: 151ea686-00ee-4421-b353-f660940a4f8b
  modified: 2026-11-10T03:19:14.427Z
---

用户 2026-11-10 明确要求：KS1 NPU 这个项目是**从零开始搭建**的，我们自身也是这套栈的开发者，不是使用者。碰到编译器（calcc / docc / tritonpass / mlirpass）、汇编 / ISA、算子库层的关键问题时，**能自己解决的就自己解决**，不要一遇到卡点就"这个要找某某同事问"。

**Why:** 全栈都在自己人手里（仓库可读可改、权限见 [[llama-npu-workspace]] 里 skill `dopamine-repos` 的权限一节），把问题推给同事既慢又把自己摆在使用者位置；下游的卡点往往就是上游一个 pass 的合同放宽。

**How to apply:**
- 遇到编译拒收 / E-TYPE / E-FORM 之类，先读上游源码（calcc 的 pass、docc 的 lower、ISA spec）定位到具体那一行合同，再判断能不能自己打补丁 —— 已经这么做过（`llama-dope/fma-per-block` 补丁）。
- 自己改完按 [[llama-npu-workspace]] 的协作规则走：有 push 权限的直接发版，没有的攒 patch 提 PR；署名守 [[no-ai-attribution]]。
- 只有真正需要别人的权限 / 固件 / 发版动作时才去找人，并且带着已定位的根因和补丁去，而不是带着问题去。
