CREATE TABLE IF NOT EXISTS stored_bar_identity (
    hf_ticker VARCHAR NOT NULL,
    bar_date DATE NOT NULL,
    ticker VARCHAR,
    spell_id VARCHAR,
    cik BIGINT,
    PRIMARY KEY (hf_ticker, bar_date)
);
