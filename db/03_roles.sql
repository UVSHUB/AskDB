-- AskDB Read-Only Role & Hardening (Defense-in-Depth Layer 1)
-- Run as superuser (postgres) after restoring askdb_sample.dump / askdb_full.dump
-- or after applying db/01_schema.sql.

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'askdb_reader') THEN
        CREATE ROLE askdb_reader LOGIN PASSWORD 'askdb_reader_dev';
    END IF;
END
$$;

-- Enforce read-only transactions and bounded query runtime at the role level
ALTER ROLE askdb_reader SET default_transaction_read_only = on;
ALTER ROLE askdb_reader SET statement_timeout = '15s';
ALTER ROLE askdb_reader SET lock_timeout = '3s';
ALTER ROLE askdb_reader SET idle_in_transaction_session_timeout = '10s';
ALTER ROLE askdb_reader SET search_path = cricket, zomato, flipkart;

-- Revoke default public privileges
REVOKE ALL ON DATABASE askdb FROM PUBLIC;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON SCHEMA public FROM askdb_reader;

-- Grant minimal connection & schema usage on allowlisted schemas only
GRANT CONNECT ON DATABASE askdb TO askdb_reader;

DO $$
DECLARE
    s TEXT;
BEGIN
    FOREACH s IN ARRAY ARRAY['cricket', 'zomato', 'flipkart'] LOOP
        IF EXISTS (SELECT 1 FROM information_schema.schemata WHERE schema_name = s) THEN
            EXECUTE format('GRANT USAGE ON SCHEMA %I TO askdb_reader', s);
            EXECUTE format('REVOKE ALL ON ALL TABLES IN SCHEMA %I FROM askdb_reader', s);
            EXECUTE format('GRANT SELECT ON ALL TABLES IN SCHEMA %I TO askdb_reader', s);
            EXECUTE format('ALTER DEFAULT PRIVILEGES IN SCHEMA %I GRANT SELECT ON TABLES TO askdb_reader', s);
        END IF;
    END LOOP;
END
$$;

-- Allow pg_trgm similarity functions in public if extension is installed there
GRANT USAGE ON SCHEMA public TO askdb_reader;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM askdb_reader;

-- Harden dangerous pg_catalog functions (file reads, config mutation, DoS, large objects)
DO $$
DECLARE
    fn_sig TEXT;
BEGIN
    FOREACH fn_sig IN ARRAY ARRAY[
        'pg_catalog.pg_read_file(text)',
        'pg_catalog.pg_read_file(text, bigint, bigint)',
        'pg_catalog.pg_read_file(text, bigint, bigint, boolean)',
        'pg_catalog.pg_read_binary_file(text)',
        'pg_catalog.pg_read_binary_file(text, bigint, bigint)',
        'pg_catalog.pg_read_binary_file(text, bigint, bigint, boolean)',
        'pg_catalog.pg_ls_dir(text)',
        'pg_catalog.pg_ls_dir(text, boolean, boolean)',
        'pg_catalog.pg_stat_file(text)',
        'pg_catalog.pg_stat_file(text, boolean)',
        'pg_catalog.set_config(text, text, boolean)',
        'pg_catalog.pg_reload_conf()',
        'pg_catalog.pg_rotate_logfile()',
        'pg_catalog.pg_terminate_backend(integer)',
        'pg_catalog.pg_cancel_backend(integer)',
        'pg_catalog.lo_import(text)',
        'pg_catalog.lo_import(text, oid)',
        'pg_catalog.lo_export(oid, text)',
        'pg_catalog.pg_sleep(double precision)'
    ] LOOP
        BEGIN
            EXECUTE format('REVOKE EXECUTE ON FUNCTION %s FROM PUBLIC, askdb_reader', fn_sig);
        EXCEPTION WHEN undefined_function THEN
            -- Ignore signatures not present in this Postgres minor version
            NULL;
        END;
    END LOOP;
END
$$;
