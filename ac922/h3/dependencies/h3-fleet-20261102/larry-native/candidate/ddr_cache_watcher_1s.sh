#!/bin/sh
# DDR page-cache watcher, 1s cadence. The base is shared, while the LoRA path
# is supplied by the selected trusted recipe so ref544 and ref768 reclaim the
# cache pages for the artifact they actually loaded.
LORA=${1:?usage: ddr_cache_watcher_1s.sh ADAPTER_PATH}
while true; do
  /home/user1/ac922-video-a14b-research-20261024/venv/bin/python - "$LORA" <<'PYW' >/dev/null 2>&1
import os
import sys
for f in ("/home/debian/h3-fix2-weights-20261031/minimax_h3_ref2va_pruned-Q4_K_M.gguf", sys.argv[1]):
    try:
        fd = os.open(f, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except OSError:
        pass
PYW
  sleep 1
done
