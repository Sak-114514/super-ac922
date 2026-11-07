#!/bin/zsh
set -euo pipefail
HOST="${H3_SSH_HOST:-ac922}"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" \
  'if ! bash /home/debian/research/h3-service/operations/start.sh > /home/debian/research/h3-service/runtime/last-oneclick-start.json 2>&1; then tail -20 /home/debian/research/h3-service/runtime/last-oneclick-start.json; exit 1; fi'
echo "生成卡与前后处理已就绪。API： http://127.0.0.1:${H3_LOCAL_API_PORT:-8765}/h3"
echo "此窗口用于本机安全隧道；关闭窗口不会中止已提交的生成任务。"
exec ssh -o BatchMode=yes -o ConnectTimeout=10 \
  -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -N -L "${H3_LOCAL_API_PORT:-8765}:127.0.0.1:8080" "$HOST"
