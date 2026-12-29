-- Least-privilege PostgreSQL roles for RAGForge.
--
-- Run as a role that may create roles, once BEFORE and once AFTER the first migration (the
-- second run narrows the grants on tables that exist only then):
--
--   psql "$ADMIN_URL" -v ON_ERROR_STOP=1 \
--        -v migrator_password="$MIGRATOR_PASSWORD" -v app_password="$APP_PASSWORD" \
--        -v backup_password="$BACKUP_PASSWORD" -f deploy/postgres/roles.sql
--
-- Re-running it is safe and also rotates the passwords. Without backup_password there is no
-- role for backups (managed backups do not need one).
--
--   ragforge_migrator  owns the schema. Used by 'alembic upgrade' and the operator
--                      commands that delete data ('ragforge ops purge').
--   ragforge_app       used by the API and the workers. Reads and writes rows. Cannot
--                      create, alter, truncate or drop anything, delete rows (except old
--                      usage statistics), or change the credential audit trail.
--   ragforge_backup    used by deploy/backup. Reads every table and nothing else.

\set QUIET on

SELECT format('CREATE ROLE %I LOGIN', r)
  FROM unnest(ARRAY['ragforge_migrator', 'ragforge_app']) r
 WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = r)
\gexec

ALTER ROLE ragforge_migrator PASSWORD :'migrator_password'
  NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS;
ALTER ROLE ragforge_app PASSWORD :'app_password'
  NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS;

-- A request must never hold a transaction (and its locks) open indefinitely.
ALTER ROLE ragforge_app SET idle_in_transaction_session_timeout = '60s';

SELECT format('REVOKE ALL ON DATABASE %I FROM PUBLIC', current_database()) \gexec
SELECT format('GRANT CONNECT ON DATABASE %I TO ragforge_migrator, ragforge_app',
              current_database()) \gexec

REVOKE ALL ON SCHEMA public FROM PUBLIC;
GRANT USAGE, CREATE ON SCHEMA public TO ragforge_migrator;
GRANT USAGE ON SCHEMA public TO ragforge_app;

-- Tables that exist already (upgrading an installation, or a restored backup).
GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA public TO ragforge_app;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO ragforge_app;

-- Tables future migrations create. Membership lets this script set the defaults on
-- managed services, where the administrator is not a superuser.
GRANT ragforge_migrator TO CURRENT_USER;
ALTER DEFAULT PRIVILEGES FOR ROLE ragforge_migrator IN SCHEMA public
  GRANT SELECT, INSERT, UPDATE ON TABLES TO ragforge_app;
ALTER DEFAULT PRIVILEGES FOR ROLE ragforge_migrator IN SCHEMA public
  GRANT USAGE ON SEQUENCES TO ragforge_app;

-- Tables the application may read but not rewrite: the schema version, and the audit trail
-- of credential changes (append-only for the application).
SELECT 'REVOKE INSERT, UPDATE ON alembic_version FROM ragforge_app'
 WHERE to_regclass('public.alembic_version') IS NOT NULL \gexec
SELECT 'REVOKE UPDATE ON api_credential_events FROM ragforge_app'
 WHERE to_regclass('public.api_credential_events') IS NOT NULL \gexec

-- Usage statistics are sums without a source: the API and the workers apply their retention.
SELECT 'GRANT DELETE ON usage_rollups TO ragforge_app'
 WHERE to_regclass('public.usage_rollups') IS NOT NULL \gexec

\if :{?backup_password}
SELECT 'CREATE ROLE ragforge_backup LOGIN'
 WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'ragforge_backup')
\gexec
ALTER ROLE ragforge_backup PASSWORD :'backup_password'
  NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS;
ALTER ROLE ragforge_backup SET default_transaction_read_only = on;
SELECT format('GRANT CONNECT ON DATABASE %I TO ragforge_backup', current_database()) \gexec
GRANT USAGE ON SCHEMA public TO ragforge_backup;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO ragforge_backup;
GRANT SELECT ON ALL SEQUENCES IN SCHEMA public TO ragforge_backup;
ALTER DEFAULT PRIVILEGES FOR ROLE ragforge_migrator IN SCHEMA public
  GRANT SELECT ON TABLES TO ragforge_backup;
ALTER DEFAULT PRIVILEGES FOR ROLE ragforge_migrator IN SCHEMA public
  GRANT SELECT ON SEQUENCES TO ragforge_backup;
\endif
