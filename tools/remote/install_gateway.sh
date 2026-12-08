#!/usr/bin/env bash
# Install homeai-remote (the phone gateway) as a system unit, plus a polkit rule so adam can restart it without a
# password (plans/ANDROID_APP_V1_PLAN.md step 2). Needs sudo:
#   sudo tools/remote/install_gateway.sh            # install, enable, start
#   sudo tools/remote/install_gateway.sh --undo     # stop, disable, remove
# The keys must exist first (homeai-user pair <name> makes them) and the relay must know the relay key's sha256
# (tools/remote/deploy_relay.sh puts it there).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
UNIT=/etc/systemd/system/homeai-remote.service
RULE=/etc/polkit-1/rules.d/50-homeai-remote.rules
[[ $EUID -eq 0 ]] || { echo "run with sudo" >&2; exit 1; }
OWNER="${SUDO_USER:-}"; [[ -n "$OWNER" && "$OWNER" != root ]] || { echo "run with sudo from your own account" >&2; exit 1; }
OWNER_UID="$(id -u "$OWNER")"; OWNER_HOME="$(getent passwd "$OWNER" | cut -d: -f6)"
if [[ "${1:-}" == "--undo" ]]; then
    systemctl disable --now homeai-remote.service || true
    rm -f "$UNIT" "$RULE"; systemctl daemon-reload; echo "removed"; exit 0
fi
[[ -f "$OWNER_HOME/.config/homeai/remote/noise_static" ]] || { echo "no keys yet: run  homeai-user pair $OWNER  first" >&2; exit 1; }
sed -e "s#@USER@#$OWNER#g" -e "s#@UID@#$OWNER_UID#g" -e "s#@HOME@#$OWNER_HOME#g" -e "s#@REPO@#$REPO#g" \
    "$REPO/deploy/systemd/homeai-remote.system.service.in" > "$UNIT"
sed "s/@USER@/$OWNER/g" "$REPO/deploy/polkit/50-homeai-remote.rules.in" > "$RULE"
chmod 644 "$UNIT" "$RULE"
systemctl daemon-reload
systemctl enable --now homeai-remote.service
sleep 3; systemctl --no-pager --lines=5 status homeai-remote.service || true
