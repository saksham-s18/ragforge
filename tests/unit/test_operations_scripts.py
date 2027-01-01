"""backup.sh and test_alerts.sh, run with stand-ins for age, PostgreSQL and Docker (Linux).

The rehearsal (deploy/rehearsal) runs them with the real ones.
"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="scripts for Linux containers")
DEPLOY = Path(__file__).parents[2] / "deploy"


def _program(directory: Path, name: str, text: str) -> None:
    path = directory / name
    path.write_text("#!/bin/bash\n" + text)
    path.chmod(0o755)


class Backup:
    """The container of backup.sh: its directories are below ``root``."""

    def __init__(self, root: Path) -> None:
        self.root = root
        for name in ("bin", "backups", "private", "status", "run/secrets"):
            (root / name).mkdir(parents=True)
        text = (DEPLOY / "backup/backup.sh").read_text(encoding="utf-8")
        for name in ("/backups", "/private", "/status", "/run/secrets"):
            text = text.replace(name, f"{root}{name}")
        (root / "backup.sh").write_text(text)
        (root / "run/secrets/DATABASE_URL").write_text("postgresql://u:p@h:5432/db")
        (root / "run/secrets/BACKUP_KEY").write_text("age1key")
        # "Encrypted" is a first line. Before it decrypts, EXCHANGE replaces the stored file, as
        # somebody could who writes to the storage at that moment.
        _program(
            root / "bin",
            "age",
            'if [ "$1" = --encrypt ]; then echo AGE; cat; exit; fi\n'
            f'[ -z "${{EXCHANGE:-}}" ] || cp "$EXCHANGE" {root}/backups/ragforge-*.age\n'
            'head -n1 "$4" | grep -q AGE || { echo bad file >&2; exit 1; }\n'
            'tail -n +2 "$4"\n',
        )
        _program(root / "bin", "pg_dump", "echo the data")
        _program(root / "bin", "pg_restore", f"cat >{root}/restored")
        _program(root / "bin", "psql", 'case "$*" in *count*) echo 0 ;; esac')

    def run(self, *command: str, **variables: str) -> subprocess.CompletedProcess[str]:
        (self.root / "restored").unlink(missing_ok=True)
        return subprocess.run(
            ["bash", str(self.root / "backup.sh"), *command],
            env={"PATH": f"{self.root}/bin:{os.environ['PATH']}", **variables},
            capture_output=True,
            text=True,
            timeout=30,
        )

    @property
    def files(self) -> list[Path]:
        return list((self.root / "backups").iterdir())

    @property
    def restored(self) -> str | None:
        path = self.root / "restored"
        return path.read_text() if path.exists() else None


@pytest.fixture
def backup(tmp_path: Path) -> Backup:
    return Backup(tmp_path)


def _create(backup: Backup) -> tuple[Path, str]:
    done = backup.run("create")
    assert done.returncode == 0, done.stderr
    (file,) = backup.files
    checksum = done.stdout.strip().rsplit("sha256 ", 1)[1]
    assert checksum == hashlib.sha256(file.read_bytes()).hexdigest()
    return file, checksum


def test_a_restore_needs_the_checksum_or_an_explicit_override(backup: Backup) -> None:
    file, checksum = _create(backup)
    for variables in ({}, {"RAGFORGE_BACKUP_SHA256": ""}, {"RAGFORGE_BACKUP_UNVERIFIED": "1"}):
        refused = backup.run("restore", file.name, **variables)
        assert refused.returncode == 1 and "needs RAGFORGE_BACKUP_SHA256" in refused.stderr
        assert backup.restored is None
    assert backup.run("restore", file.name, RAGFORGE_BACKUP_SHA256=checksum).returncode == 0
    assert backup.restored == "the data\n"
    assert backup.run("restore", file.name, RAGFORGE_BACKUP_UNVERIFIED="yes").returncode == 0
    assert backup.restored == "the data\n"
    assert backup.run("verify", file.name).returncode == 1  # no table in "the data"
    assert not list((backup.root / "private").iterdir())  # the copies are gone


def test_another_file_is_never_restored(backup: Backup, tmp_path: Path) -> None:
    file, checksum = _create(backup)
    forged = tmp_path / "forged"
    forged.write_text("AGE\nDROP TABLE documents\n")

    # Exchanged after the check: what was checked is restored.
    done = backup.run("restore", file.name, RAGFORGE_BACKUP_SHA256=checksum, EXCHANGE=str(forged))
    assert done.returncode == 0, done.stderr
    assert file.read_bytes() == forged.read_bytes()  # it was exchanged
    assert backup.restored == "the data\n"

    # Exchanged before; the override does not weaken a checksum that is given.
    done = backup.run(
        "restore", file.name, RAGFORGE_BACKUP_SHA256=checksum, RAGFORGE_BACKUP_UNVERIFIED="yes"
    )
    assert done.returncode == 1 and "is not the backup with this checksum" in done.stderr
    assert backup.restored is None


@pytest.mark.parametrize("program", ["exit 1", "cat >/dev/null; exit 1", "cat >/dev/null; echo"])
def test_a_backup_without_a_checksum_is_a_failure(backup: Backup, program: str) -> None:
    _program(backup.root / "bin", "sha256sum", program)
    done = backup.run("create")
    assert done.returncode != 0
    assert "created" not in done.stdout
    assert backup.files == []
    assert not (backup.root / "status/last").exists()  # so the missing backup is reported


@pytest.mark.parametrize("program", ["pg_dump", "age", "tee"])
def test_a_backup_that_breaks_off_is_a_failure(backup: Backup, program: str) -> None:
    _program(backup.root / "bin", program, "echo half; exit 1")
    assert backup.run("create").returncode != 0
    assert backup.files == []


# Counts as Alertmanager 0.35 does: notifications_total before the first attempt, the requests
# after each, notifications_failed_total when it gives up.
_ALERTMANAGER = r"""
cd "$STATE"
case "$*" in
*amtool*)
  case "$*" in *severity=page*) touch page ;; *) touch ticket ;; esac ;;
*wget*)
  echo x >>polls
  for channel in page ticket; do
    mode=$PAGE; [ $channel = page ] || mode=$TICKET
    sent=0 requests=3 refused=1 given_up=0
    if [ -e $channel ]; then
      sent=1
      case $mode in
      ok) requests=4 ;;
      503) requests=$((3 + $(wc -l <polls))) refused=$((requests - 2)) ;;
      hang) ;;
      exhausted) requests=6 refused=4 given_up=1 ;;
      race) requests=4; [ $(($(wc -l <polls) % 2)) = 0 ] || refused=2 ;;
      esac
    fi
    labels="integration=\"slack\"${NAMES-,receiver_name=\"$channel\"}"
    echo "alertmanager_notifications_total{$labels} $sent"
    echo "alertmanager_notification_requests_total{$labels} $requests"
    echo "alertmanager_notification_requests_failed_total{$labels} $refused"
    echo "alertmanager_notifications_failed_total{$labels,reason=\"serverError\"} $given_up"
  done ;;
*logs*) echo "error on https://hooks.example/secret" ;;
esac
"""


def _test_alerts(root: Path, page: str, ticket: str, **variables: str) -> tuple[int, str]:
    (root / "bin").mkdir()
    (root / "state").mkdir()
    _program(root / "bin", "docker", _ALERTMANAGER)
    done = subprocess.run(
        ["bash", str(DEPLOY / "test_alerts.sh")],
        env={
            "PATH": f"{root}/bin:{os.environ['PATH']}",
            "STATE": str(root / "state"),
            "PAGE": page,
            "TICKET": ticket,
            "RAGFORGE_ALERT_TEST_SECONDS": "4",
            **variables,
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert "hooks.example" not in done.stdout + done.stderr  # the address is a secret
    return done.returncode, done.stdout + done.stderr


def test_the_alert_test_passes_when_both_channels_accept(tmp_path: Path) -> None:
    code, said = _test_alerts(tmp_path, "ok", "ok")
    assert code == 0 and "Both channels accepted" in said


@pytest.mark.parametrize(
    ("page", "ticket", "said"),
    [
        ("503", "503", "not accepted in time: page ticket"),
        ("ok", "503", "not accepted in time: ticket"),
        ("hang", "ok", "not accepted in time: page"),
        ("exhausted", "ok", "refused the message: page"),
        ("ok", "exhausted", "refused the message: ticket"),
        ("race", "ok", "FAILED"),  # a failure that is counted an instant later
    ],
)
def test_the_alert_test_fails_without_a_delivery(
    tmp_path: Path, page: str, ticket: str, said: str
) -> None:
    code, output = _test_alerts(tmp_path, page, ticket)
    assert code == 1 and said in output
    assert "Both channels accepted" not in output


def test_the_alert_test_needs_numbers_of_each_channel(tmp_path: Path) -> None:
    code, said = _test_alerts(tmp_path, "ok", "ok", NAMES="")
    assert code == 1 and "recreate Alertmanager" in said
    compose = (DEPLOY / "compose.monitoring.yml").read_text(encoding="utf-8")
    assert "--enable-feature=receiver-name-in-metrics" in compose
