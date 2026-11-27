---
name: ks1-board-lock
description: ks1-vm 板锁被 agentos-inference 常驻占用，如何查占用、经管理接口借还板子
metadata:
  node_type: memory
  type: reference
  originSessionId: 151ea686-00ee-4421-b353-f660940a4f8b
  modified: 2026-11-23T04:13:27.403Z
---

ks1-vm（`npu4-2chip`，192.168.10.187）只有一颗设备 `/dev/calculet0` 和一把锁
`/opt/data/locks/board.lock`，常被 **`agentos-inference.service`（AgentOS npu4 演示线）** 常驻占着。
该服务下三个进程：`agentos-model-host`（Main PID，HTTP 4001/4002）、**`calculet-reasoner`（真正持 flock 的）**、
`calculet-chat`（模型实例）。消费方是 joey 的 agentrt webdemo（8790/8797）。代码来自 dopamine main 的 `bitbi/`
加 jw238 的 dort/libdope/docl；当前版本的本地补丁署名 teaboy62。

**查占用**（机器上没有 `dort` 命令）：
- `flock -n /opt/data/locks/board.lock true` —— exit 0 = 空闲，1 = 被占
- `sudo fuser -v /opt/data/locks/board.lock` —— 看持锁进程（名字被截成 `calculet-reason`）
- 决定性测试是真去 `eager.open`，探锁只是旁证

**借还板子**（管理接口走 **HTTPS**、自签证书，用 `curl -sk`；`authentication = "none"` 本机直连即可）：
```
curl -sk https://127.0.0.1:4001/api/admin/models                 # 看 active/queued，确认空闲
curl -sk -X POST -H 'Content-Type: application/json' \
  -d '{"model":"qwen36-35b-a3b"}' https://127.0.0.1:4001/api/admin/models/unload   # 放锁
... 用板 ...
curl -sk -X POST ... /api/admin/models/load                      # 还回去
curl -sk -X POST .../v1/chat/completions -d '{...}'              # 冒烟测试确认健康
```
只 unload 模型**不动服务**，`agentos-model-host` 和 reasoner 继续活着，比 `systemctl stop` 轻得多，
恢复也只要一条 POST。HTTP 直连会得到 `Empty reply from server`（它只收 TLS）。

⚠ **2026-11-23 实测：npu4 板上现在是厂商固件 C920_main（rt 2.1），不是 DeviceRT，我们的 dort `eager.open` 在线协议闸就被拒**（零写入）。
要在 npu4 上跑 vllm-dope 得先重刷 DeviceRT，会影响演示服务，需用户协调。借还流程本身照下文没问题（11-23 借还一次、冒烟通过）。

⚠ 抢占前要有人授权：设备层的约定是「后端不抢、不杀，停服与复服由人做」。2026-11-10 这次是用户问过老板后批准的，
且确认 `active=0, queued=0`、已空转 3 小时。见 [[solve-it-ourselves]]、[[llama-npu-workspace]]。
