> 任务名：llama.cpp 自研 NPU 后端适配开发
> 任务描述：
> 为自研 NPU 开发 llama.cpp 硬件后端插件，打通完整 GGUF 推理链路。

- 对接自研 NPU 驱动 / Runtime，在 llama.cpp 后端层新增`ggml_backend_npu`实现；
- 支持 GGUF 标准量化权重（K 系列、M 系列、IQ 系列块量化、FP16、INT8 等），完成 ggml 算子在 NPU 上的映射、分块计算、权重在线反量化；
- 实现 Prefill、Decode 推理流程，KV Cache 在 NPU 存储上管理；
- 对齐参考（llama.cpp CPU 后端）精度，测试时延、吞吐，做算子调度优化；
- 保留 llama.cpp 原有上层应用入口，支持 server 服务、交互式推理，可在 NPU 后端和其他后端之间切换
