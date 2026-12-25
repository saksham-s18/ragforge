"""What a pipeline backlog means and what to do about it."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class Finding:
    level: Literal["ok", "warning", "error"]
    check: str
    message: str


def diagnose_backlog(backlog: Mapping[str, Any], max_age_seconds: float) -> list[Finding]:
    """Findings from the gauges of ``PostgresOperations.pipeline_backlog``.

    A document is accepted, published to Kafka and then indexed by a worker. Which of the two
    ages grows tells which half has stopped.
    """
    findings: list[Finding] = []
    unpublished = backlog["outbox_oldest_pending_seconds"]
    unfinished = backlog["jobs_oldest_unfinished_seconds"]
    if unpublished > max_age_seconds:
        findings.append(
            Finding(
                "error",
                "publisher",
                f"{backlog['outbox_pending']} event(s) unpublished, the oldest for "
                f"{unpublished:.0f} s: the outbox publisher or Kafka is down or too slow; check "
                "the log of 'ragforge worker outbox'",
            )
        )
    elif unfinished > max_age_seconds:
        findings.append(
            Finding(
                "error",
                "indexing",
                f"{backlog['jobs_unfinished']} document(s) not searchable, the oldest for "
                f"{unfinished:.0f} s, although events are published: the indexing workers are "
                "down or too slow. If Kafka lost data, run 'ragforge ops requeue-unfinished'",
            )
        )
    else:
        findings.append(
            Finding("ok", "pipeline", f"{backlog['jobs_unfinished']} document(s) being indexed")
        )
    if backlog["outbox_expired_leases"]:
        findings.append(
            Finding(
                "warning",
                "leases",
                f"{backlog['outbox_expired_leases']} event(s) claimed by a publisher that "
                "stopped; a running publisher takes them over by itself",
            )
        )
    if backlog["outbox_dead_letter"]:
        findings.append(
            Finding(
                "error",
                "dead_letters",
                f"{backlog['outbox_dead_letter']} event(s) failed for good: read last_error in "
                "outbox_events, remove the cause, then run 'ragforge outbox replay-dead-letters'",
            )
        )
    if backlog["jobs_failed"]:
        findings.append(
            Finding("warning", "jobs", f"{backlog['jobs_failed']} indexing job(s) failed")
        )
    if backlog["migrations_open"]:
        findings.append(
            Finding(
                "warning",
                "migrations",
                f"{backlog['migrations_open']} embedding migration(s) open: finish or cancel "
                "them, retention skips their collections",
            )
        )
    return findings


__all__ = ["Finding", "diagnose_backlog"]
