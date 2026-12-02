#!/bin/bash
# cron: */5 * * * * scripts/healthcheck.sh
curl -sf -m 5 "${GATE_URL:-http://127.0.0.1:8101}/health" >/dev/null ||   { echo "$(date '+%F %T') gate down: restarting"; sudo systemctl restart llmlingua-gate; }
