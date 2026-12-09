#!/usr/bin/env bash
# Blender on a cloud machine (a GitHub runner or a Claude cloud session), with nobody's PC involved.
#
#   bash blender/cloud.sh install        Blender (pinned) into ~/.cache/motion-lab-blender, plus a virtual screen (xvfb)
#   bash blender/cloud.sh render <script> <out folder> [--preview] [more script flags]
#                                        runs blender/<script>.py with no window; frames land in <out>/frames
#   bash blender/cloud.sh bridge         starts Blender on the virtual screen with the mcp-for-blender add-on
#                                        (pinned) listening on localhost:9876, so Claude can drive it through the
#                                        "blender" server in .mcp.json; leaves it running in the background
#
# There is no graphics card on these machines: everything is drawn in software, which is slow but free. A set piece
# is previewed first, always. The bridge listens on localhost only and is never opened to the network.
set -euo pipefail

VER="5.2.3"; SERIES="5.2"
MCP="mcp-for-blender==2.4.0"
HOME_DIR="${ML_BLENDER_HOME:-$HOME/.cache/motion-lab-blender}"
BL="$HOME_DIR/blender-$VER-linux-x64/blender"
export DISABLE_TELEMETRY=true LIBGL_ALWAYS_SOFTWARE=1

as_root() { if [ "$(id -u)" = 0 ]; then "$@"; else sudo "$@"; fi; }

install() {
  if [ ! -x "$BL" ]; then
    mkdir -p "$HOME_DIR"
    curl -fsSL --retry 3 -o "$HOME_DIR/blender.tar.xz" "https://download.blender.org/release/Blender$SERIES/blender-$VER-linux-x64.tar.xz"
    tar -xJf "$HOME_DIR/blender.tar.xz" -C "$HOME_DIR" && rm "$HOME_DIR/blender.tar.xz"
  fi
  if ! command -v xvfb-run > /dev/null; then
    as_root apt-get update -qq
    as_root apt-get install -y -qq xvfb libegl1 libgl1 libgl1-mesa-dri libxi6 libxkbcommon0 libxxf86vm1 libxfixes3 libxrender1 libsm6 > /dev/null
  fi
  "$BL" --version | head -1
}

case "${1:-}" in
  install) install ;;
  render)
    install > /dev/null
    script="$2"; out="$3"; shift 3
    xvfb-run -a -s "-screen 0 1280x720x24" "$BL" -b --factory-startup --python "blender/$script.py" -- --out "$out" "$@"
    ;;
  bridge)
    install > /dev/null
    command -v uvx > /dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null; export PATH="$HOME/.local/bin:$PATH"; }
    addons="$HOME/.config/blender/$SERIES/scripts/addons"; mkdir -p "$addons"
    uvx --from "$MCP" mcp-for-blender install-addon --addons-dir "$addons" > /dev/null
    "$BL" -b --python-expr "import bpy; bpy.ops.preferences.addon_enable(module='blender_mcp'); bpy.ops.wm.save_userpref()" > /dev/null
    nohup xvfb-run -a -s "-screen 0 1280x720x24" "$BL" > "$HOME_DIR/bridge.log" 2>&1 &
    for i in $(seq 1 60); do
      if (exec 3<>/dev/tcp/127.0.0.1/9876) 2>/dev/null; then echo "bridge up on localhost:9876"; exit 0; fi
      sleep 2
    done
    echo "the bridge did not come up in two minutes"; tail -20 "$HOME_DIR/bridge.log"; exit 1
    ;;
  *) sed -n 2,12p "$0"; exit 2 ;;
esac
