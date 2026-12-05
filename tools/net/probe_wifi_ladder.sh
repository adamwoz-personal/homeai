#!/bin/sh
# Walk the Wi-Fi repair ladder for real, through the same unit Jarvis uses (plans/SELF_HEALING_PLAN.md step 5).
#
# Why: the watchdog's reload and PCI-reset steps were only ever run in unit tests. This takes the network down on
# purpose (Wi-Fi radio off, as adam), so each `systemctl start homeai-fix-wifi` (--now) escalates one rung:
# reconnect, reload the driver, reset the card. It then checks that the card came back as a network device, and
# turns the radio back on. With the radio off no rung can reconnect, so all three run. Network down ~1-2 min.
# Run it only when Adam says the network may drop. Always ends with the radio on and `nmcli connection up`.
#
# Usage: tools/net/probe_wifi_ladder.sh [connection]     (as adam; results in ~/homeai-bench/wifi-ladder-*.log)
set -u
conn=${1:-bednarz}
log=~/homeai-bench/wifi-ladder-$(date +%Y%m%d-%H%M%S).log
since=$(date '+%Y-%m-%d %H:%M:%S')
restore() {
    nmcli radio wifi on
    sleep 8
    nmcli connection up "$conn" >/dev/null 2>&1 || true
}
trap restore EXIT INT TERM
{
    echo "start $since"
    nmcli radio wifi off && echo "radio off"
    sleep 3
    for rung in 1 2 3; do
        t0=$(date +%s)
        systemctl start homeai-fix-wifi.service; rc=$?
        echo "rung $rung: rc=$rc in $(( $(date +%s) - t0 ))s; wifi device: $(ls /sys/class/net | grep -c '^wl')"
    done
    trap - EXIT INT TERM
    restore
    t0=$(date +%s)
    until ping -c1 -W2 "$(ip -4 route show default | awk '/via/{print $3; exit}')" >/dev/null 2>&1; do
        [ $(( $(date +%s) - t0 )) -gt 60 ] && { echo "gateway still silent 60 s after radio on"; break; }
        sleep 2
    done
    echo "back after $(( $(date +%s) - t0 ))s; $(nmcli -t -f DEVICE,STATE device | grep '^wl')"
    echo "--- watchdog journal"
    journalctl -u homeai-fix-wifi --since "$since" --no-pager -o cat | grep -E 'wifi-watchdog|->'
    echo "--- kernel"
    journalctl -k --since "$since" --no-pager -o cat | grep -E 'mt7925e' | sort | uniq -c | sort -rn | head -8
} 2>&1 | tee "$log"
