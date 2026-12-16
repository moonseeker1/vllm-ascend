#!/usr/bin/env bash
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
set -u
export IR_AB_DIR=/opt/dsv41
export PYTHONPATH="/branch/vllm-src:/branch/ascend:/opt/dsv41/site${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="/branch/system-runtime:${LD_LIBRARY_PATH:-}"
cd -- "$(dirname -- "$0")"

export VLLM_HOST_IP="${1:?请传本机业务 IP}" HCCL_IF_IP="$1"
export GLOO_SOCKET_IFNAME=${2:-enp39s0f3}
export TP_SOCKET_IFNAME="$GLOO_SOCKET_IFNAME" HCCL_SOCKET_IFNAME="$GLOO_SOCKET_IFNAME"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY HCCL_INTRA_ROCE_ENABLE
export VLLM_USE_V2_MODEL_RUNNER=1 PYTHONHASHSEED=0 ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export CPU_AFFINITY_CONF=1 HCCL_ALGO=level0:fullmesh
export HCCL_NPU_SOCKET_PORT_RANGE=61200-61263 HCCL_IF_BASE_PORT=61300
export HCCL_BUFFSIZE=1024 HCCL_OP_EXPANSION_MODE=CCU_SCHED HCCL_EXEC_TIMEOUT=2040 HCCL_CONNECT_TIMEOUT=1200
export VLLM_RPC_TIMEOUT=3600000 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export OMP_PROC_BIND=false OMP_NUM_THREADS=10 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH="$(python3 -c 'from importlib.metadata import distribution; print(distribution("memcache-hybrid").locate_file("memcache_hybrid/lib"))')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:-$PWD/mmc-local.conf}"
test -r "$MMC_LOCAL_CONFIG_PATH" || { echo "缺少 $MMC_LOCAL_CONFIG_PATH" >&2; exit 1; }

export VLLM_LOGGING_LEVEL=INFO
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
test -r "$IR_AB_DIR/kfp32.so" && test "$(cat "$IR_AB_DIR/mode")" = 1 || exit 1
export DSV41_PREWARM_CANNBOTDSL=1 DSV41_DSL_REPORT_DIR=/tmp/dsv41-dsl-reports
export CANNBOTDSL_CACHE_DIR=/root/.cache/cannbotdsl/dsv41-a5-59943b958-082 CANNBOTDSL_CACHE_MEM_MAX=256
mkdir -p "$DSV41_DSL_REPORT_DIR"
exec vllm serve "${3:-/model}" \
    --host "$1" --port 29400 --served-model-name dsv4_1 --api-server-count 8 --enable-logging-iteration-details --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/tmp/dsv41-profile", "torch_profiler_with_stack": false, "torch_profiler_with_memory": false}' \
    --data-parallel-size 8 --data-parallel-size-local 8 \
    --data-parallel-address "$1" --data-parallel-rpc-port 33361 --tensor-parallel-size 1 --enable-expert-parallel \
    --max-model-len 1048576 --block-size 128 --max-num-seqs 16 --max-num-batched-tokens 8192 --enable-chunked-prefill \
    --gpu-memory-utilization 0.93 --quantization deepseek_v4_fp8 --trust-remote-code \
    --engram-config '{"cpu_offload":false,"dp_shared_memory":false,"embedding_across_dp":true}' \
    --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
    --enable-prompt-tokens-details --default-chat-template-kwargs '{"enable_thinking":false}' \
    --enable-prefix-caching --swa-bounded-replay --enforce-eager \
    --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
    --enable-eplb \
    --eplb-config '{"num_redundant_experts": 32, "window_size": 100, "step_interval": 1000, "use_async": true, "log_balancedness": true, "log_balancedness_interval": 50}' \
    --kernel-config '{"moe_backend": "deep_gemm_mega_moe"}' --additional-config '{"enable_deepgemm_c2_projection": true, "engram_ep8_row_sharding": true, "enable_fused_mc2": 3, "enable_cpu_binding": true, "multistream_engram_overlap": true, "multistream_overlap_shared_expert": false, "multistream_dsv4_dsa_overlap": true, "eplb_config": {"mode": "dynamic", "load_collection_phase": "prefill"}, "enable_deepgemm_mega_gate": true, "enable_deepgemm_mega_mhc": true, "enable_deepgemm_mhc_fp8_handoff": true, "deepgemm_mega_moe_low_latency": false}' \
    --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_load_failure_policy":"fail",
      "kv_connector_extra_config":{"connectors":[
        {"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":23270,
         "kv_connector_extra_config":{"prefill":{"dp_size":8,"tp_size":1},"decode":{"dp_size":8,"tp_size":1}}},
        {"kv_connector":"AscendStoreConnector","kv_role":"kv_producer",
         "kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0","use_layerwise":false}}
      ]}}'
