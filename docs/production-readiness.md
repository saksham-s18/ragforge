# Production readiness

What must be true before RAGForge serves real users, and who has shown it. For the person who approves
the launch.

**State on 29 December 2026: not ready.** The software side is rehearsed on one machine with stand-ins.
Nothing in the section [On the real host](#on-the-real-host) has been done.

## Shown by the rehearsal and tests

Repeat with `bash deploy/rehearsal/run.sh all` and, with Internet access,
`bash deploy/rehearsal/public_tls.sh`.

- [x] Unsafe configuration does not start; the database roles are as narrow as described
- [x] Tenants cannot see each other's documents, also after every recovery
- [x] Files cannot reach secrets, network or other processes
- [x] The clients in both images accept publicly trusted certificates, and refuse expired, foreign and
      self-signed ones
- [x] Encrypted backup, copy to another place, restore from that copy alone, comparison of all tables
- [x] Loss of PostgreSQL, Qdrant and Kafka, each with all data
- [x] LLM failover and daily budget, with simulated providers
- [x] Alerts, their end, the heartbeat and a broken channel, with simulated channels
- [x] Update, failed update, return to the previous release

## On the real host

Every item needs a date and a name.

**Host and network**

- [ ] Linux 5.13 or newer; `flock` installed; time synchronized
- [ ] Only 80, 443 and SSH reachable from outside, checked from outside; `/metrics` and `/health/ready`
      not passed on by the reverse proxy
- [ ] PostgreSQL, Qdrant and Kafka reachable only from this host
- [ ] `docker compose run --rm ops ragforge ops tls` ends with 0: valid, publicly trusted or own CA,
      more than 14 days left
- [ ] Automatic renewal of the proxy's certificate, renewed once

**Release**

- [ ] Image from the release workflow, by digest; its scan read, not only passed
- [ ] `config check` for every role without warnings that nobody has accepted
- [ ] `deploy.sh` run twice; then a return to the previous image
- [ ] Extraction works with `RAGFORGE_EXTRACTION_SANDBOX=required`

**Alerts**

- [ ] `bash deploy/test_alerts.sh`, and the person on duty confirms that the page woke them
- [ ] The heartbeat service raises the alarm after `docker compose stop alertmanager`
- [ ] Names and phone numbers of the people on duty written down

**Backups**

- [ ] Backup storage at another provider or place, with copies that this host cannot delete
- [ ] The private key in two places, neither of them this host nor the backup storage
- [ ] The checksum of every backup kept apart from the backups
- [ ] A restore on another machine, from the storage, with the key from its safe place; duration written
      down and within the [objective](operations.md#recovery-objectives)

**LLM**

- [ ] Spending limit in the account of both providers
- [ ] `RAGFORGE_LLM_DAILY_BUDGET_USD` and the prices agree with your contracts
- [ ] `ragforge ops llm --execute --max-cost-usd 0.05` ends with 0: both keys and the failover work
- [ ] Contracts allow sending document excerpts to both providers

**Load**

- [ ] A day of expected traffic on this host; memory flat, the
      [targets](capacity.md#targets-to-start-with) met
- [ ] Search measured with your own largest tenant

**People**

- [ ] A security test by somebody who did not write this
- [ ] Two people have done the [restore](operations.md#restore) from the documentation alone
