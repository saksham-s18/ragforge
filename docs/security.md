# Security

What protects RAGForge, what the review of 29 December 2026 (M2.8) found, and which risks remain.
For the person who decides about operating it, and for reviewers. The review was made by the
development side with the source code at hand; it does not replace a test by an outside party.

## Trust boundaries

| From | What it is trusted with | What stops it |
|---|---|---|
| Anonymous client | nothing | key check before any work; 8 places for bodies above 64 KiB; failed logins limited per address; `/health/ready` checks the dependencies at most once a second |
| Client with a key | the data of its tenant, within the key's scopes | the tenant comes only from the key. Every search in Qdrant is filtered by tenant, and PostgreSQL authorizes every hit again before its text is used |
| Uploaded file | nothing | parsed by a process that can read neither secrets nor other processes, has no network and cannot write files or start processes ([below](#files)) |
| Text in documents | nothing | fenced in the prompt; a model can still be misled ([what holds regardless](documents.md#text-in-documents-is-data)) |
| LLM provider | questions and the excerpts for them | receives no keys, names or ids of tenants. Its answers are text and are never executed |
| Backup storage | encrypted files | cannot read them. Can replace them: compare the [checksum](operations.md#backup) |
| Application role in PostgreSQL | rows, not the schema | cannot delete documents or change the audit trail |
| Whoever controls the Docker host or the migrator role | everything | nothing in RAGForge |

## Review of M2.8

Reviewed: authentication and keys, tenant isolation in every route and query, limits, upload and
extraction, LLM routing, backup and restore, database roles, `deploy.sh`, both workflows and the
images. No way to read or change data of another tenant was found.

| Finding | Severity | Now |
|---|---|---|
| The process that parses uploaded files could read `/run/secrets` and the environment of the service, and reach the network. A flaw in a PDF or image library would have exposed every credential. The documentation claimed the opposite | high | fixed: kernel sandbox, required in production |
| Backups were encrypted but not authenticated: whoever can write to the storage could plant one, and a restore runs its SQL with the rights of the schema owner | medium | fixed: `create` prints a checksum, and `restore` refuses a file without it, unless told otherwise explicitly |
| No limit on what answers may cost | medium | fixed: daily budgets for the deployment and per tenant |
| Requests with a valid key but without the scope were never limited, each with a database lookup | low | fixed: a limit of their own |
| `/health/ready` needs no key and used a database connection each time | low | fixed: one check per second at most |
| A deleted or wrong webhook for alerts went unnoticed | medium | fixed: an alert through both channels, and `deploy/test_alerts.sh` |
| Two deployments at the same time could return to the wrong image | low | fixed: a lock, where `flock` exists (Linux) |
| The release workflow accepted commits that were never merged | medium | fixed: only commits of the default branch |

Accepted, with the reason:

- *A refused key of the primary LLM provider is not passed to the fallback.* It would hide a mistake
  that has to be repaired; clients get 500 until then.
- *Revoking a key leaves the key that it was rotated to valid.* If a key leaked, revoke both.
- *The application role may change `api_credentials`*, because `ragforge api-keys` uses it. Somebody
  who controls the API process can create keys.
- *`roles.sql` receives passwords as variables.* A PostgreSQL server that logs every statement logs
  them. Switch `log_statement` off for that session.
- *The address of an LLM provider may be `http://`*, for tests. `ragforge ops tls` reports it.

## Files

Before it reads the first byte of a file, the parser process gives up its rights with Landlock and
seccomp, for good: it can read only the Python installation, and cannot open sockets, write, start
programs or processes, signal other processes, or change limits, priorities or scheduling, whether its own
or those of the service. When its time is up, its whole process group is ended. The same probe that read a secret in the image of M2.7 is refused
everything now; the rehearsal repeats it in the running container.

Needs Linux 5.13 or newer, and a container runtime that allows Landlock (Docker does by default).
`RAGFORGE_EXTRACTION_SANDBOX=required`, as in `production.env.example`, refuses files if it is
missing; the default `auto` logs a warning and continues without.

## Image

Known vulnerabilities by Grype, 29 December 2026:

| | Critical | High | Medium | Low | Negligible |
|---|---|---|---|---|---|
| M2.7 | 0 | 29 | 79 | 13 | 45 |
| M2.8 | 0 | 9 | 21 | 8 | 32 |

Debian offers no fix for any of the high ones. 20 are gone because the programs and libraries are
gone: package manager, login, mount, `bash`, `tar`, `sed`, `perl`, the `openssl` command, SQLite,
ncurses and others. `sh` is still there for `docker compose exec api sh`. Their files remain in the
lower layers of the image, out of reach of a running container.

The other 9 are 5 vulnerabilities, counted once per package:

| | In | Why RAGForge does not reach it |
|---|---|---|
| CVE-2026-95619 | libstdc++ | needs `operator new` with an alignment and a size close to the address space, chosen by the attacker |
| CVE-2026-102010 | libstdc++ | `std::erase_if` on a priority queue; no library here is known to use it |
| CVE-2026-146837 | glibc | `catopen` with a `LANG` chosen by the attacker; the environment is fixed |
| CVE-2026-146838 | glibc | conversion of the character set CP1255 with `iconv`; Python uses its own codecs |
| CVE-2026-120664 | OpenSSL | certificates with IP address blocks, in a program that accepts invalid certificates |

This is a judgement from the descriptions, not a proof. Python 3.14 has nine findings (medium and
below) whose fix exists only in later Python versions; they are in modules that RAGForge does not use
with foreign data. The build fails when a high or critical finding has a fix. Build a new image at
least monthly: fixes arrive with the base image.

**Pillow, CVE-2026-137940.** There is no fixed version; 13.0.0 is the newest. The flaw needs a call of
`ImageMath`, which RAGForge and its libraries do not make for uploaded files. Pillow runs on uploads
only inside the sandbox. CI ignores exactly this number; remove the exception when a release appears.

## Reporting

Report a vulnerability privately to the owner of the repository, not in a public issue.
