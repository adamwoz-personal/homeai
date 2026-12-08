#!/usr/bin/env bash
# Put the HomeAI relay on the EC2 web host (plans/ANDROID_APP_V1_PLAN.md step 3). Idempotent; run from this box:
#   tools/remote/deploy_relay.sh [--dry-run]
# Does, in order (Adam 2026-12-08: route through the website's ALB; the EC2's port 80 is reachable only from it):
#   1. ACM certificate for jarvis.wosotowsky.org (DNS validation in Route 53; AWS renews it), added to the ALB's
#      HTTPS listener as an extra (SNI) certificate. The listener's rules are untouched: everything already goes to
#      the EC2's nginx on port 80, where the new server block answers only for this name.
#   2. DNS: jarvis.wosotowsky.org A alias -> the ALB.
#   3. On the EC2 over ssh (HOMEAI_EC2, default ec2-user@3.14.8.82; key HOMEAI_EC2_KEY, default ~/adam.id_ed25519;
#      sudo there): user homeai-relay, /opt/homeai-relay/{relay.py,venv with websockets},
#      /etc/homeai-relay/home_key.sha256 (the sha256 only; the key stays here), the systemd unit, the nginx server
#      block (nginx -t before reload). The website's own config is untouched.
#   4. Checks: the site answers as before; /home without the key is 401; /app answers.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
HOST="${HOMEAI_EC2:-ec2-user@3.14.8.82}"
KEYFILE="${HOMEAI_EC2_KEY:-$HOME/adam.id_ed25519}"   # the EC2 login key
SSHO=(-i "$KEYFILE" -o IdentitiesOnly=yes -o BatchMode=yes)
NAME=jarvis.wosotowsky.org
ZONE_NAME=wosotowsky.org.
REGION=us-east-2
DRY=0; [[ "${1:-}" == "--dry-run" ]] && DRY=1
say() { echo "== $*"; }
run() { echo "+ $*"; [[ $DRY -eq 1 ]] || "$@"; }

ALB_NAME=wosotowsky-web-alb
ZONE="$(aws route53 list-hosted-zones-by-name --dns-name "$ZONE_NAME" --query 'HostedZones[0].Id' --output text)"
read -r ALB_ARN ALB_DNS ALB_ZONE < <(aws elbv2 describe-load-balancers --region "$REGION" --names "$ALB_NAME" \
    --query 'LoadBalancers[0].[LoadBalancerArn,DNSName,CanonicalHostedZoneId]' --output text)
LISTENER="$(aws elbv2 describe-listeners --region "$REGION" --load-balancer-arn "$ALB_ARN" \
    --query 'Listeners[?Port==`443`].ListenerArn' --output text)"

say "certificate for $NAME"
CERT_ARN="$(aws acm list-certificates --region "$REGION" --certificate-statuses ISSUED PENDING_VALIDATION \
    --query "CertificateSummaryList[?DomainName=='$NAME'].CertificateArn | [0]" --output text)"
if [[ "$CERT_ARN" == "None" || -z "$CERT_ARN" ]]; then
    if [[ $DRY -eq 1 ]]; then echo "+ aws acm request-certificate --domain-name $NAME --validation-method DNS"; CERT_ARN=DRY
    else CERT_ARN="$(aws acm request-certificate --region "$REGION" --domain-name "$NAME" --validation-method DNS \
                     --query CertificateArn --output text)"; sleep 10; fi
fi
if [[ "$CERT_ARN" != DRY ]]; then
    read -r VNAME VVALUE < <(aws acm describe-certificate --region "$REGION" --certificate-arn "$CERT_ARN" \
        --query 'Certificate.DomainValidationOptions[0].ResourceRecord.[Name,Value]' --output text)
    VCHANGE="{\"Changes\":[{\"Action\":\"UPSERT\",\"ResourceRecordSet\":{\"Name\":\"$VNAME\",\"Type\":\"CNAME\",\"TTL\":300,\"ResourceRecords\":[{\"Value\":\"$VVALUE\"}]}}]}"
    run aws route53 change-resource-record-sets --hosted-zone-id "$ZONE" --change-batch "$VCHANGE" --output text --query 'ChangeInfo.Status'
    run aws acm wait certificate-validated --region "$REGION" --certificate-arn "$CERT_ARN"
fi
run aws elbv2 add-listener-certificates --region "$REGION" --listener-arn "$LISTENER" \
    --certificates "CertificateArn=$CERT_ARN" --output text --query 'Certificates[0].CertificateArn'

say "DNS $NAME -> $ALB_NAME"
CHANGE="{\"Changes\":[{\"Action\":\"UPSERT\",\"ResourceRecordSet\":{\"Name\":\"$NAME\",\"Type\":\"A\",\"AliasTarget\":{\"HostedZoneId\":\"$ALB_ZONE\",\"DNSName\":\"dualstack.$ALB_DNS\",\"EvaluateTargetHealth\":false}}}]}"
run aws route53 change-resource-record-sets --hosted-zone-id "$ZONE" --change-batch "$CHANGE" --output text --query 'ChangeInfo.Status'

KEY_SHA="$("$REPO/.venv/bin/python" -m homeai.remote.gateway relay-key)"
BEFORE="$(curl -s -o /dev/null -w '%{http_code} %{size_download}' https://wosotowsky.org/)"
say "site before: $BEFORE"

say "relay on $HOST"
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
cp "$REPO/homeai/remote/relay.py" "$REPO/deploy/relay/homeai-relay.service" "$REPO/deploy/relay/$NAME.conf" "$STAGE/"
echo "$KEY_SHA" > "$STAGE/home_key.sha256"
run scp -q "${SSHO[@]}" "$STAGE"/* "$HOST:/tmp/"
REMOTE=$(cat <<REMOTE_EOF
set -euo pipefail
id homeai-relay >/dev/null 2>&1 || sudo useradd --system --no-create-home --shell /sbin/nologin homeai-relay
sudo install -d -m 755 /opt/homeai-relay
sudo install -d -m 750 -g homeai-relay /etc/homeai-relay
sudo install -m 644 /tmp/relay.py /opt/homeai-relay/relay.py
sudo install -m 640 -g homeai-relay /tmp/home_key.sha256 /etc/homeai-relay/home_key.sha256
[[ -x /opt/homeai-relay/venv/bin/python ]] || sudo python3 -m venv /opt/homeai-relay/venv
sudo /opt/homeai-relay/venv/bin/pip install -q --upgrade 'websockets>=13'
sudo install -m 644 /tmp/homeai-relay.service /etc/systemd/system/homeai-relay.service
sudo systemctl daemon-reload; sudo systemctl enable -q homeai-relay; sudo systemctl restart homeai-relay
CONF_DIR=/etc/nginx/conf.d
# The website's block must be port 80's explicit default: conf.d (this block) is included before it, and nginx
# otherwise makes the first block it reads the default (2026-12-08: the site answered 404). Adam approved this edit.
if ! sudo grep -q 'listen  *80 default_server;' /etc/nginx/nginx.conf; then
    sudo cp -p /etc/nginx/nginx.conf /root/nginx.conf.before-homeai-relay
    sudo sed -i -e 's/^\( *listen  *\)80;/\180 default_server;/' -e 's/^\( *listen  *\)\[::\]:80;/\1[::]:80 default_server;/' /etc/nginx/nginx.conf
    sudo nginx -t || { sudo cp -p /root/nginx.conf.before-homeai-relay /etc/nginx/nginx.conf; exit 1; }
fi
sudo install -m 644 /tmp/$NAME.conf \$CONF_DIR/$NAME.conf
sudo nginx -t && sudo systemctl reload nginx
rm -f /tmp/relay.py /tmp/home_key.sha256 /tmp/homeai-relay.service /tmp/$NAME.conf
systemctl is-active homeai-relay; free -m | sed -n 2p; ps -o rss= -C python3 -C python | sort -n | tail -1
REMOTE_EOF
)
if [[ $DRY -eq 1 ]]; then echo "$REMOTE"; exit 0; fi
ssh "${SSHO[@]}" "$HOST" "$REMOTE"

say "checks"
AFTER="$(curl -s -o /dev/null -w '%{http_code} %{size_download}' https://wosotowsky.org/)"
echo "site after: $AFTER (before: $BEFORE)"
if [[ "$AFTER" != "$BEFORE" ]]; then
    # 2026-12-08: conf.d is included before the website's own `server_name _` block, so without default_server on
    # the website's listen lines a new block here became nginx's default for port 80 and the site answered 404.
    echo "ROLLING BACK: the site's answer changed; the relay's nginx block is moved to /root/$NAME.conf.off"
    ssh "${SSHO[@]}" "$HOST" "sudo mv /etc/nginx/conf.d/$NAME.conf /root/$NAME.conf.off && sudo nginx -t && sudo systemctl reload nginx"
    echo "site now: $(curl -s -o /dev/null -w '%{http_code} %{size_download}' https://wosotowsky.org/)"
    exit 1
fi
echo "/home without key: $(curl -s -o /dev/null -w '%{http_code}' -H 'Connection: Upgrade' -H 'Upgrade: websocket' \
     -H 'Sec-WebSocket-Version: 13' -H 'Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==' \
     --connect-to "$NAME:443:$ALB_DNS:443" https://$NAME/home) (want 401)"
echo "/other path: $(curl -s -o /dev/null -w '%{http_code}' --connect-to "$NAME:443:$ALB_DNS:443" https://$NAME/x) (want 404)"
