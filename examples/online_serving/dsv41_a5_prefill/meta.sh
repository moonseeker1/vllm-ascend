#!/usr/bin/env bash
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
set -u
set -o pipefail
cd -- "$(dirname -- "$0")"
export LD_LIBRARY_PATH="$(python3 -c 'from importlib.metadata import distribution; print(distribution("memcache-hybrid").locate_file("memcache_hybrid/lib"))')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MMC_META_CONFIG_PATH="${MMC_META_CONFIG_PATH:-$PWD/mmc-meta.conf}"
exec python3 -c 'from memcache_hybrid import MetaService; MetaService.main()'
