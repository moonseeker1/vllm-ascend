# A5 Prefill: EP8 Engram HBM row sharding

This package records the three-file EP8 staging change recovered from the final layer of the `59943b958-a5-p-row8-eplb-20261208-c2dsl` P image. The patch was reconstructed against the immediately preceding image layer. That preimage already implements EDP row sharding. The patch adds the explicit EP8 mode, allocates temporary load buffers on CPU, and writes the shards into their final HBM allocation through DeepEP.

## Prerequisites

- One 8-card Ascend A5 Prefill instance with local DP8 / EP8, TP1, and the v2 model runner.
- DeepSeek-V4.1-Flash with native MXFP8 Engram storage, 24 hash heads and embedding dimension 256.
- The matching vLLM and vLLM-Ascend image stack. Its base supplies the Engram DP group and row-sharded storage. DeepEP-Ascend must expose `EngramBuffer` and its native `write` path must accept CPU sources for synchronous H2D during weight initialization.

## Apply and launch

The final P image already includes the patch. For a source build using its matching preimage, run from the vLLM-Ascend code root:

```bash
git apply --check /path/to/row8-final.patch
git apply /path/to/row8-final.patch
```

Merge the following arguments into the known-good A5 P launcher. Keep its model, networking, existing kernel settings, and P-side KV connector. Merge the additional-config field into its JSON object.

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
# Add the following to vllm serve.
--data-parallel-size 8 --data-parallel-size-local 8 \
--tensor-parallel-size 1 --enable-expert-parallel \
--engram-config '{"cpu_offload":false,"dp_shared_memory":false,"embedding_across_dp":true}' \
--additional-config '{"engram_ep8_row_sharding":true}'
```

The combined benchmark launcher used 8 API servers, a batch budget of 8192, and dynamic EPLB. For an Engram-only A/B, hold these and all other settings fixed while changing the Engram mode.

## Check and roll back

Look for `EP8 CPU staging rows=... HBM destination` and `Initialized EDP-row-sharded Engram HBM storage` with EDP=8 in the startup logs. Verify a successful generation request and record per-rank HBM use and KV cache capacity before increasing load. CPU staging is during initialization, with the steady-state shards in HBM.

To return to the previous Host UVA path, remove `engram_ep8_row_sharding`, set `{"cpu_offload":true,"dp_shared_memory":true}` in the Engram config, remove `embedding_across_dp`, and restart with the original launcher and shared-memory sizing.

## Historical measurement

20K–40K input, CC48, 1,000 requests. On npu5 the combined Prefill change reached **9.539 QPS versus 7.661 QPS (+24.51%)**, with mean TTFT of **4.88 s** and computed Prefill throughput of **191,157 tokens/s**. The same combined configuration reached **9.893 QPS** after warm-up on npu6. The bundle combined HBM row sharding, MegaMoE, MegaMHC, multi-stream execution, eight API servers and an 8192 batch budget while retaining dynamic EPLB. These observations characterize the combined configuration.

## Patch verification

The reconstructed patch passes `git apply --check` against the image preimage. The three resulting source files match the final image layer byte for byte, and their Python syntax parses. An A5 runtime rerun and a port to the fork's current main are pending.
