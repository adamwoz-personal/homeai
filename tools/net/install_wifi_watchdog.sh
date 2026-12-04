#!/bin/sh
# Install (or update) the Wi-Fi watchdog and Jarvis's self-healing units (plans/SELF_HEALING_PLAN.md):
#   homeai-wifi-watchdog.timer   root, every minute: reconnect / reload / reset the card when the gateway is silent
#   homeai-fix-wifi.service      the same, at once, when Jarvis is asked ("fix the network")
#   homeai-fix-dns.service       restart systemd-resolved
#   /etc/polkit-1/rules.d/50-homeai-fix.rules   lets user adam start only those two fix units
# Why and how: tools/net/wifi_watchdog.py. The script is copied root-owned out of the repo on purpose.
# Usage: sudo tools/net/install_wifi_watchdog.sh        Undo: sudo tools/net/install_wifi_watchdog.sh --remove
set -eu
here=$(dirname "$(readlink -f "$0")")
units="homeai-wifi-watchdog.service homeai-wifi-watchdog.timer homeai-fix-wifi.service homeai-fix-dns.service"
if [ "${1:-}" = "--remove" ]; then
    systemctl disable --now homeai-wifi-watchdog.timer || true
    for u in $units; do rm -f "/etc/systemd/system/$u"; done
    rm -f /usr/local/lib/homeai/wifi_watchdog.py /etc/polkit-1/rules.d/50-homeai-fix.rules
    systemctl daemon-reload
    echo "removed (outage history kept in /var/lib/homeai-wifi-watchdog)"
    exit 0
fi
pci=""
for d in /sys/class/net/*; do
    if [ -d "$d/wireless" ] && [ -e "$d/device" ]; then pci=$(basename "$(readlink -f "$d/device")"); fi
done
case "$pci" in
    [0-9a-f][0-9a-f][0-9a-f][0-9a-f]:*) ;;
    *) echo "no Wi-Fi card found to reset (is the Wi-Fi up?); not installing" >&2; exit 1 ;;
esac
install -d -m 755 /usr/local/lib/homeai /var/lib/homeai-wifi-watchdog
install -m 644 -o root -g root "$here/wifi_watchdog.py" /usr/local/lib/homeai/wifi_watchdog.py
for u in $units; do
    sed "s/@PCI@/$pci/g" "$here/$u" > "/etc/systemd/system/$u"
    chmod 644 "/etc/systemd/system/$u"
done
install -m 644 -o root -g root "$here/50-homeai-fix.rules" /etc/polkit-1/rules.d/50-homeai-fix.rules
systemctl daemon-reload
systemctl enable --now homeai-wifi-watchdog.timer
/usr/bin/python3 -I /usr/local/lib/homeai/wifi_watchdog.py --pci "$pci" --dry-run
echo "installed (Wi-Fi card $pci); watch it with: journalctl -u homeai-wifi-watchdog -u homeai-fix-wifi -f"
