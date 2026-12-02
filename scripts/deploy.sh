#!/bin/bash
# Deploy the gate on an AMD ROCm box (Ubuntu tested). Assumes /opt/context-gate layout.
set -eu
DIR=/opt/context-gate
python3 -m venv "$DIR/venv"
"$DIR/venv/bin/pip" install -r gate/requirements-pinned.txt --index-url https://download.pytorch.org/whl/rocm6.2 --extra-index-url https://pypi.org/simple
# apply the llmlingua 0.2.2 compat patch (keeps a .bak next to the file):
SP=$("$DIR/venv/bin/python" -c "import llmlingua,os;print(os.path.dirname(llmlingua.__file__))")
cp -n "$SP/prompt_compressor.py" "$SP/prompt_compressor.py.bak"
patch -p0 -d "$SP" < gate/patches/llmlingua-0.2.2-past_key_values.patch
"$DIR/venv/bin/python" gate/make_sd_fp16.py
sudo useradd -r -m contextgate 2>/dev/null || true
sudo mkdir -p "$DIR"; sudo cp gate/gate_server.py "$DIR/"
sudo cp gate/llmlingua-gate.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now llmlingua-gate
sleep 30; curl -sf localhost:8101/health && echo
