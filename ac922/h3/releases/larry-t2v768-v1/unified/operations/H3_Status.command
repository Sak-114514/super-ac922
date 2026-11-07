#!/bin/bash
set -euo pipefail
ssh -o BatchMode=yes -o ConnectTimeout=10 "${H3_SSH_HOST:-ac922}" \
  'bash /home/debian/research/h3-service/operations/status.sh'
