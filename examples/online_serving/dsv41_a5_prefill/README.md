# 12 月 11 日 · 单 P 约 35 QPS 的实测配置

复现这两轮请使用 [serve-35qps.sh](serve-35qps.sh) 和 [p90-client.py](p90-client.py)。下方 12 月 8 日的 run.sh 和 prefill.patch 内置启动参数仅对应早期版本。实测版使用 HIXL EPLB、C2 blocked pages、FlashMLA native 路径、65536 上下文、0.90 显存比例、MooncakeConnectorV2 单连接器和 D DP16 配置。单 P 请求不包含真实 D 推理。

| 轮次 | 成功 / 失败 | 秒 | QPS | TTFT 样本 | TTFT P50 / P99（秒） |
| --- | --- | --- | --- | --- | --- |
| 首轮 | 20000 / 0 | 574.559 | 34.8093 | 16144 | 2.626 / 4.169 |
| 复测 | 20000 / 0 | 572.085 | 34.9598 | 16210 | 2.624 / 3.964 |

两轮共用 8 张 A5、同一个服务进程组。CC96，RR 不限，61440 输入、55296 共享前缀、输出 1。使用 completions Token IDs，每轮生成独立盐。TTFT 只统计能提取首个非空输出的请求。另测 RR40 的两轮为 36.62、36.63 QPS，不能混用。

## 复现步骤

实测镜像 ID 为 `sha256:f783efcf64033c686b9cdf28c1ac9aa1a4e587ef91671fc72e1fe7c85214dd92`。它与早期示例的镜像 ID 不同，但两者有序 RootFS 层列表完全一致。直接从实测容器核对了补丁内 8 个 Python 文件的 SHA-256。启动脚本原文 SHA-256 为 `523e6caf9c4e8803b9eb456d2bdce6e93e6c26717024b9c1b29309cd019c66df`。实测容器使用 host 网络、host IPC、特权模式及宿主机驱动、设备和 HCCN 配置。需在具备这些依赖和访问权限的专用 A5 环境运行。只加载可信模型。

在已按上述条件准备好的实测镜像容器中，挂载本目录、权重和历史数据集。进入本目录，设置 HOST_IP、NIC、MODEL_DIR 和 DATASET。第一个终端启动 P，第二个终端等服务就绪后顺序运行两轮。无需启动本目录中的 MMC 服务。

```bash
bash serve-35qps.sh "$HOST_IP" "$NIC" "$MODEL_DIR"
```

```bash
set -e
curl -fsS "http://$HOST_IP:29480/health"
for round in 1 2; do
    python3 -u p90-client.py "$HOST_IP" 29480 96 "cc96-round-$round" --dataset "$DATASET"
done
```

客户端保留历史发包和统计逻辑，改为显式指定数据集，并在发压前校验前 20000 行原始字节 SHA-256 为 `0669022a381a3c9ffee6154c6fa74d17278c4da3babfd672e83c68315ce015a6`。检查 result.json 的 completed=20000、failed=0、total_output_tokens=20000。镜像、数据、权重和外部算子不随仓库发布。以上为历史实测，尚未从此分支重跑。

---

# A5 EP8 Prefill · 历史优化版源码包

[查看原始 17 文件提交](https://github.com/moonseeker1/vllm-ascend/commit/084f4f5c929e7a9483566c0ee7a329acccd07b3a) · [完整 git am 补丁](./prefill.patch)

此分支以 fork 的 main 为分发入口。运行时请在独立的历史源码目录应用补丁，避免将两个版本混用。补丁包含下述八个 Python 文件的全部增量和部署目录。

```bash
git clone --single-branch --branch feature/dsv41-a5-prefill-c2dsl-20261216 https://github.com/moonseeker1/vllm-ascend.git flash-source
cd flash-source
cp examples/online_serving/dsv41_a5_prefill/prefill.patch ../prefill.patch
echo "47f4c24bbcd7c2b86b3749993390c93148753f5d81d291a2b2fd5970fedda55f  ../prefill.patch" | sha256sum -c -
git fetch origin 59943b958535335707995ae40aa6af7a8ff23d0f
git switch -c local-a5-prefill FETCH_HEAD
git am ../prefill.patch
sha256sum -c examples/online_serving/dsv41_a5_prefill/image-source.sha256
```

# DeepSeek V4.1 Flash · Ascend A5 单 P（EP8）

本目录保存 2026-12-08 的 row8、EPLB 和 C2/DSL 预热版本。适用范围为 8 张 A5 的 Prefill 生产端。分支从 vllm-ascend `59943b958535335707995ae40aa6af7a8ff23d0f` 起步，配套 vLLM 为 `c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15`。

## 代码和运行路径

| 位置 | 行为与限制 |
| --- | --- |
| `vllm_ascend/ascend_config.py` | 解析 Engram EP8 行切分开关，具体启动参数见 [serve.sh](serve.sh)。 |
| `models/deepseek_v41/engram/{embedding,edp_buffer}.py` | 跨 DP 行切分和远端行读取。要求 EDP8、TP1、原生 24×256 MXFP8，关闭 CPU offload 与 DP 共享内存。依赖 DeepEP EngramBuffer。 |
| `models/deepseek_v41/{compressor,c2_projection}.py` | C2 BF16 投影使用 FP32 累加。M ≤ 192 走回退路径，预编译逐行覆盖 193 至 max_tokens，生成代码由编译器去重。 |
| `models/deepseek_v41/cannbot_warmup.py` | 各 worker 初始化 QW、MLA、QLI、QSLI 的可调用缓存。通过 DSV41_PREWARM_CANNBOTDSL=1 启用，预热本身不执行推理。 |
| `attention/{dsa_v41,ir_ab}.py` | 符合形状、精度和连续性要求的 Prefill 使用逆 RoPE 与 MX 量化融合路径。mode 文件首字节 1 为启用，0 为回退，2 为差异诊断。模块加载时仍需要共享库。 |

后四行的路径相对于 `vllm_ascend/`。MegaMoE、MegaGate、MegaMHC、MHC FP8 handoff、动态 EPLB 和多流能力由依赖栈提供，启动脚本启用对应配置。EPLB 采用 32 个冗余专家、窗口 100、间隔 1000、异步重排和 Prefill 负载采集。没有改写路由来强制均衡。

## 复现

1. 在 Linux A5 主机准备匹配的驱动、8 张空闲设备、可信的 DeepSeek V4.1 Flash 模型目录和已导入的历史镜像。镜像标签为 `dsv41-ascend-private:59943b958-a5-p-row8-eplb-20261208-c2dsl`，完整 ID 见 [run.sh](run.sh)。脚本只使用本地精确 ID。使用原有运行环境中的 DeepGEMM、DeepEP、CannBotDSL、ops、memcache-hybrid 和 /opt/dsv41/kfp32.so。仓库没有分发镜像、二进制或权重。仅安装通用 wheel 无法复现。
2. 在仓库根目录核对原始文件，然后替换下列主机、网卡和权重路径变量。脚本以只读挂载覆盖容器中的 8 个源码文件和部署配置，保留原镜像的其余依赖。脚本启用了 trust_remote_code，仅加载可信权重。

```bash
recipe=examples/online_serving/dsv41_a5_prefill
sha256sum -c "$recipe/image-source.sha256"
export HOST_IP="<host IPv4>" NIC="<network interface>" MODEL_DIR="<absolute model directory>"
bash "$recipe/run.sh"
```

3. [start.sh](start.sh) 在临时目录生成 MMC 配置，启动元数据服务并等待 30591、30592 就绪。预留 30593、29400、33361、23270 以及 serve.sh 所列通信端口。当前模板用于独立单 P。接已有集群前须统一 MMC 拓扑、地址与对端 KV 配置。
4. 检查日志中的 C2_PRECOMPILE complete、DSL_WARM complete 和符合条件请求的 IR_ACTIVE。执行 `curl -fsS "http://$HOST_IP:29400/health"`，再核对 metrics 中各 engine 请求数、缓存命中及抢占。健康检查不验证推理准确性。

## 对照与验收

服务为 DP8、TP1、EP8、API8、Eager，启用分块 Prefill、前缀缓存、DSpark 投 5 和 MooncakeConnectorV2 + AscendStoreConnector。每 rank 16 条、8192 tokens，显存比例 0.93。对照时固定输入顺序、模板、长度、并发与请求率，分别隔离缓存盐值。报告首次编译时间和正式轮 TTFT、完成数、错误数及 QPS。先验证融合与回退路径的数值差异，再验证真实 P/D 输出。

image-source.sha256 对应历史镜像内的原始 8 个 Python 文件。新增的 run.sh 是复现入口，未在新机器上实测。这里没有宣称单项收益或精度验收通过。
