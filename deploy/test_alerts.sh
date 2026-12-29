#!/usr/bin/env bash
# Sends one test message to the page channel and one to the ticket channel, through the running
# Alertmanager and its real webhooks, and reports whether the services accepted them:
#
#   export COMPOSE_FILE=compose.production.yml:compose.monitoring.yml ...   as for deploy.sh
#   bash deploy/test_alerts.sh
#
# People receive these messages: announce the test. That they were accepted does not show that
# they were seen, so ask the person on duty whether the page rang.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export MSYS_NO_PATHCONV=1

in_alertmanager() { docker compose exec -T alertmanager "$@"; }
sent() { # total or failed: messages to chat channels since Alertmanager started
  in_alertmanager wget -qO- http://127.0.0.1:9093/metrics |
    awk -v name="alertmanager_notifications_$1" \
      'index($0, name "{") == 1 && /integration="slack"/ {n += $NF} END {print n + 0}'
}
send() { # severity
  in_alertmanager amtool alert add --alertmanager.url=http://127.0.0.1:9093 \
    --end="$(date -u -d '+10 minutes' +%Y-%m-%dT%H:%M:%SZ)" \
    alertname="RagforgeDeliveryTest$id" severity="$1" \
    --annotation=summary="TEST of the $1 channel, no action needed" \
    --annotation=action="nothing; tell whoever announced this test that you saw it" \
    --annotation=runbook=docs/operations.md#alert-delivery
}

id=$(date +%s)
total=$(sent total) failed=$(sent failed_total)
send page
send ticket
for _ in $(seq "${RAGFORGE_ALERT_TEST_SECONDS:-120}"); do
  if [ "$(sent failed_total)" -gt "$failed" ]; then
    echo "FAILED: a channel refused the message" >&2
    docker compose logs --tail 5 alertmanager | sed -E 's#https?://[^" ]+#[webhook]#g' >&2
    exit 1
  fi
  if [ "$(sent total)" -ge $((total + 2)) ]; then
    echo "Both channels accepted the test message RagforgeDeliveryTest$id"
    exit 0
  fi
  sleep 1
done
echo "FAILED: the messages were not sent in time; see 'docker compose logs alertmanager'" >&2
exit 1
