#!/usr/bin/env bash
set -eo pipefail
cd /opt/dsv41
ip=${1:?usage: start.sh HOST_IP NIC [MODEL_PATH]}
nic=${2:?missing NIC}
model=${3:-/model}
test -r "$model/config.json" || { echo "Mount model at $model"; exit 2; }
python3 -c 'import ipaddress,sys,socket;ipaddress.IPv4Address(sys.argv[1]);socket.if_nametoindex(sys.argv[2])' "$ip" "$nic"
work=$(mktemp -d /tmp/dsv41.XXXXXX)
for f in mmc-local.conf mmc-meta.conf;do sed "s/@HOST_IP@/$ip/g" "$f" >"$work/$f";done
export MMC_LOCAL_CONFIG_PATH="$work/mmc-local.conf" MMC_META_CONFIG_PATH="$work/mmc-meta.conf"
bash meta.sh >"$work/meta.log" 2>&1 & meta=$!
cleanup(){ kill -TERM "$meta" 2>/dev/null || true; if [[ -n "${server:-}" ]];then kill -TERM "$server" 2>/dev/null || true;fi; }
trap cleanup EXIT
trap 'exit 143' TERM INT
echo "MMC log $work/meta.log"
for i in {1..120};do
 kill -0 "$meta" || { tail "$work/meta.log";exit 1; }
 if python3 -c 'import socket,sys; s=[socket.create_connection((sys.argv[1],p),1) for p in (30591,30592)]' "$ip" 2>/dev/null;then ready=1;break;fi
 sleep 1
done
test "${ready:-0}" = 1 || exit 1
bash serve.sh "$ip" "$nic" "$model" & server=$!
wait "$server"
