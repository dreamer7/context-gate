# Hermes-specific example: keep an untracked context-engine plugin alive across updates.
# Run it from cron right after `hermes update`; adapt paths/config keys to your setup.
#!/bin/bash
# Guard the chunked_compressor context engine across `hermes update` releases.
# Untracked non-colliding files survive the update, but the plugin subclasses internal
# APIs — after an update verify it still loads; if not, move aux compression to a
# big-window model so compaction never 400s into the main-model fallback.
set -u
REPO=/usr/local/lib/hermes-agent
MASTER=~/.hermes/context_engines/chunked_compressor
DST="$REPO/plugins/context_engine/chunked_compressor"
PY=$(ls -d ~/.hermes/tools/python-*/bin/python3 2>/dev/null | sort -V | tail -1)

# 1. redeploy from master if missing or diverged
mkdir -p "$DST"
if ! cmp -s "$MASTER/__init__.py" "$DST/__init__.py"; then
    cp "$MASTER/__init__.py" "$DST/__init__.py"
    echo "$(date '+%F %T') redeployed plugin from master copy"
fi

# 2. engine must still be selected in config
if ! grep -qE '^\s*engine:\s*chunked_compressor' ~/.hermes/config.yaml; then
    echo "$(date '+%F %T') WARN: context.engine no longer chunked_compressor"
fi

# 3. load test (contract guard raises ImportError on API drift)
if cd "$REPO" && "$PY" -c "
import sys; sys.path.insert(0,'.')
import hermes_bootstrap
from plugins.context_engine import load_context_engine
e = load_context_engine('chunked_compressor')
assert e is not None and e.name == 'chunked_compressor'
" 2>/tmp/chunked_engine_guard.err; then
    echo "$(date '+%F %T') chunked_compressor OK"
else
    echo "$(date '+%F %T') BROKEN: $(head -2 /tmp/chunked_engine_guard.err | tr '\n' ' ')"
    hermes config set auxiliary.compression.model 'gpt://<YOUR-AUX-MODEL-REF>' >/dev/null
    hermes config set auxiliary.compression.context_length 262144 >/dev/null
    echo "$(date '+%F %T') aux compression switched to qwen3.6-35b-a3b (safe fallback)"
fi