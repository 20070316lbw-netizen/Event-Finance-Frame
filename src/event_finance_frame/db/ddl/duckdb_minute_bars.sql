-- DuckDB 独立分钟行情库 (data/minute_bars.duckdb) 建表与视图 DDL
-- 仅用于 DuckDB 执行, 保留原有主键, 非空, 外键与检查约束

CREATE TABLE IF NOT EXISTS companies (
    cik BIGINT PRIMARY KEY,
    legal_name VARCHAR NOT NULL,
    ticker_current VARCHAR,
    first_seen DATE,
    last_seen DATE,
    "source" VARCHAR,
    confidence VARCHAR,

    CHECK (cik > 0)
);

CREATE TABLE IF NOT EXISTS companies_unmapped (
    ticker VARCHAR PRIMARY KEY,
    legal_name VARCHAR,
    first_seen DATE NOT NULL,
    last_seen DATE NOT NULL,
    reason VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS hf_downloads (
    hf_ticker VARCHAR PRIMARY KEY,
    remote_last_modified VARCHAR,
    remote_size_bytes BIGINT,
    first_date DATE NOT NULL,
    through_date DATE NOT NULL,
    last_bar_date DATE,
    available_last_date DATE
);

CREATE TABLE IF NOT EXISTS membership_spells (
    spell_id VARCHAR PRIMARY KEY,
    ticker VARCHAR NOT NULL,
    cik BIGINT,
    spell_no INTEGER NOT NULL,
    spell_start DATE NOT NULL,
    spell_end DATE NOT NULL,
    gap_days_prev INTEGER,
    needs_review BOOLEAN NOT NULL,

    FOREIGN KEY (cik) REFERENCES companies(cik),
    CHECK (spell_end >= spell_start),
    UNIQUE (ticker, spell_no)
);

CREATE TABLE IF NOT EXISTS ticker_map (
    ticker VARCHAR,
    cik BIGINT,
    valid_from DATE,
    valid_to DATE NOT NULL,
    "source" VARCHAR,
    confidence VARCHAR,

    PRIMARY KEY (ticker, cik, valid_from),
    FOREIGN KEY (cik) REFERENCES companies(cik),
    CHECK (valid_to >= valid_from)
);

CREATE TABLE IF NOT EXISTS stored_bar_identity (
    hf_ticker VARCHAR,
    bar_date DATE,
    ticker VARCHAR,
    spell_id VARCHAR,
    cik BIGINT,

    PRIMARY KEY (hf_ticker, bar_date)
);

CREATE TABLE IF NOT EXISTS bars_1m (
    datetime TIMESTAMP NOT NULL,
    ticker VARCHAR NOT NULL,
    hf_ticker VARCHAR NOT NULL,
    cik BIGINT,
    spell_id VARCHAR,
    open DOUBLE NOT NULL,
    high DOUBLE NOT NULL,
    low DOUBLE NOT NULL,
    "close" DOUBLE NOT NULL,
    volume BIGINT NOT NULL,
    "source" VARCHAR
);

CREATE OR REPLACE VIEW bars_1m_in_index AS
SELECT *
FROM bars_1m
WHERE spell_id IS NOT NULL;
