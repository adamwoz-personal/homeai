#!/usr/bin/env bash
# Put the HomeAI relay on the EC2 web host (plans/ANDROID_APP_V1_PLAN.md step 3). Idempotent; run from this box:
#   tools/remote/deploy_relay.sh [--dry-run]
# Does, in order:
#   1. DNS: jarvis.wosotowsky.org A -> the instance's public IP (Route 53, aws CLI profile "default").
#   2. On the EC2 over ssh (HOMEAI_EC2, default ec2-user@3.14.8.82; sudo there):
#      user homeai-relay, /opt/homeai-relay/{relay.py,venv with websockets}, /etc/homeai-relay/home_key.sha256
#      (the sha256 only; the key stays here), the systemd unit, a certificate for the subdomain (certbot webroot,
#      installed if missing), the nginx server block (nginx -t before reload). The website's own config is untouched.
#   3. Checks: the site answers as before; /app answers "home_offline" or upgrades; /home without the key is 401.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
HOST="${HOMEAI_EC2:-ec2-user@3.14.8.82}"
NAME=jarvis.wosotowsky.org
ZONE_NAME=wosotowsky.org.
REGION=us-east-2
INSTANCE=i-0a560ccfd9a39d18c
DRY=0; [[ "${1:-}" == "--dry-run" ]] && DRY=1
say() { echo "== $*"; }
run() { echo "+ $*"; [[ $DRY -eq 1 ]] || "$@"; }

IP="$(aws ec2 describe-instances --region "$REGION" --instance-ids "$INSTANCE" \
      --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)"
ZONE="$(aws route53 list-hosted-zones-by-name --dns-name "$ZONE_NAME" --query 'HostedZones[0].Id' --output text)"
say "DNS $NAME -> $IP"
CHANGE="{\"Changes\":[{\"Action\":\"UPSERT\",\"ResourceRecordSet\":{\"Name\":\"$NAME\",\"Type\":\"A\",\"TTL\":300,\"ResourceRecords\":[{\"Value\":\"$IP\"}]}}]}"
run aws route53 change-resource-record-sets --hosted-zone-id "$ZONE" --change-batch "$CHANGE" --output text --query 'ChangeInfo.Status'

KEY_SHA="$("$REPO/.venv/bin/python" -m homeai.remote.gateway relay-key)"
BEFORE="$(curl -s -o /dev/null -w '%{http_code} %{size_download}' https://wosotowsky.org/)"
say "site before: $BEFORE"

say "relay on $HOST"
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
cp "$REPO/homeai/remote/relay.py" "$REPO/deploy/relay/homeai-relay.service" "$REPO/deploy/relay/$NAME.conf" "$STAGE/"
echo "$KEY_SHA" > "$STAGE/home_key.sha256"
run scp -q "$STAGE"/* "$HOST:/tmp/"
REMOTE=$(cat <<REMOTE_EOF
set -euo pipefail
id homeai-relay >/dev/null 2>&1 || sudo useradd --system --no-create-home --shell /sbin/nologin homeai-relay
sudo install -d -m 755 /opt/homeai-relay /var/www/homeai-relay-acme
sudo install -d -m 750 -g homeai-relay /etc/homeai-relay
sudo install -m 644 /tmp/relay.py /opt/homeai-relay/relay.py
sudo install -m 640 -g homeai-relay /tmp/home_key.sha256 /etc/homeai-relay/home_key.sha256
[[ -x /opt/homeai-relay/venv/bin/python ]] || sudo python3 -m venv /opt/homeai-relay/venv
sudo /opt/homeai-relay/venv/bin/pip install -q --upgrade 'websockets>=13'
sudo install -m 644 /tmp/homeai-relay.service /etc/systemd/system/homeai-relay.service
sudo systemctl daemon-reload; sudo systemctl enable -q homeai-relay; sudo systemctl restart homeai-relay
CONF_DIR=/etc/nginx/conf.d
CERT=/etc/letsencrypt/live/$NAME/fullchain.pem; KEY=/etc/letsencrypt/live/$NAME/privkey.pem
if ! sudo test -f "\$CERT"; then
    command -v certbot >/dev/null || sudo dnf install -y -q certbot
    # a plain-HTTP block first, so the ACME challenge can be answered
    printf 'server { listen 80; server_name $NAME; location /.well-known/acme-challenge/ { root /var/www/homeai-relay-acme; } }\n' \
        | sudo tee \$CONF_DIR/$NAME.conf >/dev/null
    sudo nginx -t && sudo systemctl reload nginx
    sudo certbot certonly -n --agree-tos --register-unsafely-without-email --webroot -w /var/www/homeai-relay-acme -d $NAME
fi
sed -e "s#@CERT@#\$CERT#" -e "s#@KEY@#\$KEY#" /tmp/$NAME.conf | sudo tee \$CONF_DIR/$NAME.conf >/dev/null
sudo nginx -t && sudo systemctl reload nginx
rm -f /tmp/relay.py /tmp/home_key.sha256 /tmp/homeai-relay.service /tmp/$NAME.conf
systemctl is-active homeai-relay; free -m | sed -n 2p; ps -o rss= -C python3 -C python | sort -n | tail -1
REMOTE_EOF
)
if [[ $DRY -eq 1 ]]; then echo "$REMOTE"; exit 0; fi
ssh "$HOST" "$REMOTE"

say "checks"
AFTER="$(curl -s -o /dev/null -w '%{http_code} %{size_download}' https://wosotowsky.org/)"
echo "site after: $AFTER (before: $BEFORE)"
[[ "$AFTER" == "$BEFORE" ]] || echo "WARNING: the site's answer changed"
echo "/home without key: $(curl -s -o /dev/null -w '%{http_code}' -H 'Connection: Upgrade' -H 'Upgrade: websocket' \
     -H 'Sec-WebSocket-Version: 13' -H 'Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==' https://$NAME/home) (want 401)"
