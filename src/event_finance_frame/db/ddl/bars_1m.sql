CREATE TABLE IF NOT EXISTS bars_1m (
    datetime TIMESTAMP NOT NULL,
    ticker VARCHAR NOT NULL,
    hf_ticker VARCHAR NOT NULL,
    cik BIGINT,
    spell_id VARCHAR,
    open DOUBLE NOT NULL,
    high DOUBLE NOT NULL,
    low DOUBLE NOT NULL,
    close DOUBLE NOT NULL,
    volume BIGINT NOT NULL,
    source VARCHAR
);
