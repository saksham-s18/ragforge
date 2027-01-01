#!/usr/bin/env bash
# Sends one test message to the page channel and one to the ticket channel, through the running
# Alertmanager and its real webhooks, and reports whether both services accepted them (HTTP 200).
# Not accepted in time, for example because a service is overloaded, is a failure:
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
# What the channels did since Alertmanager started: "page ACCEPTED GIVEN_UP ticket ACCEPTED GIVEN_UP".
# alertmanager_notifications_total is of no use: it counts a message before the first attempt.
counts() {
  in_alertmanager wget -qO- http://127.0.0.1:9093/metrics | awk '
    match($0, /receiver_name="[^"]*"/) {
      channel = substr($0, RSTART + 15, RLENGTH - 16)
      known[channel] = 1
      name = substr($0, 1, index($0, "{") - 1)
      if (name == "alertmanager_notification_requests_total") accepted[channel] += $NF
      if (name == "alertmanager_notification_requests_failed_total") accepted[channel] -= $NF
      if (name == "alertmanager_notifications_failed_total") given_up[channel] += $NF
    }
    END {
      if (!("page" in known && "ticket" in known)) exit 1
      print "page", accepted["page"] + 0, given_up["page"] + 0, \
        "ticket", accepted["ticket"] + 0, given_up["ticket"] + 0
    }'
}
failed() { # reason
  echo "FAILED: $1" >&2
  docker compose logs --tail 5 alertmanager | sed -E 's#https?://[^" ]+#[webhook]#g' >&2
  exit 1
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
before=$(counts) || failed "no numbers for each channel; recreate Alertmanager with the current compose.monitoring.yml"
read -r _ page page_lost _ ticket ticket_lost <<<"$before"
send page
send ticket
seen=
deadline=$((SECONDS + ${RAGFORGE_ALERT_TEST_SECONDS:-120}))
while [ $SECONDS -lt $deadline ]; do
  sleep 1
  now=$(counts) || failed "Alertmanager does not answer"
  read -r _ page_now page_lost_now _ ticket_now ticket_lost_now <<<"$now"
  [ "$page_lost_now" -le "$page_lost" ] || failed "a channel refused the message: page"
  [ "$ticket_lost_now" -le "$ticket_lost" ] || failed "a channel refused the message: ticket"
  if [ "$page_now" -gt "$page" ] && [ "$ticket_now" -gt "$ticket" ]; then
    # Twice: a request is counted an instant before its failure is.
    if [ -n "$seen" ]; then
      echo "Both channels accepted the test message RagforgeDeliveryTest$id"
      exit 0
    fi
    seen=1
  else
    seen=
  fi
done
missing=
[ "$page_now" -gt "$page" ] || missing=" page"
[ "$ticket_now" -gt "$ticket" ] || missing="$missing ticket"
failed "not accepted in time:${missing:- unclear, try again}"
