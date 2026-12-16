#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
recipe="$PWD"
cd ../../..
: "${HOST_IP:?Set HOST_IP}" "${NIC:?Set NIC}" "${MODEL_DIR:?Set MODEL_DIR}"
test -r "$MODEL_DIR/config.json"
image=sha256:b4d729ca38d5a1c42eea5d152a3272f27ec26129bbea341d4fddc1879eb16c7f
docker image inspect "$image" >/dev/null
args=(--network host --shm-size=256g --ulimit memlock=-1:-1)
for dev in /dev/davinci{0..7} /dev/davinci_manager /dev/hisi_hdc; do
    test -c "$dev"
    args+=(--device "$dev")
done
for path in /usr/local/dcmi /usr/local/bin/npu-smi /usr/local/Ascend/driver /etc/ascend_install.info; do
    test -e "$path"
    args+=(-v "$path:$path:ro")
done
while read -r digest path; do
    [[ "$path" == vllm_ascend/*.py && "$path" != *..* ]]
    test -r "$path"
    args+=(-v "$PWD/$path:/branch/ascend/$path:ro")
done < "$recipe/image-source.sha256"
for f in start.sh serve.sh meta.sh mmc-local.conf mmc-meta.conf mode; do
    args+=(-v "$recipe/$f:/opt/dsv41/$f:ro")
done
exec docker run --rm "${args[@]}" -v "$(realpath "$MODEL_DIR"):/model:ro" \
    --entrypoint bash "$image" -ec '
    echo "d905c9c6cb8838fc4a360367bec22b6abe05f0ab289c13aa315c3ad14c21be98  /opt/dsv41/kfp32.so" | sha256sum -c -
    exec bash /opt/dsv41/start.sh "$@"' bash "$HOST_IP" "$NIC" /model
