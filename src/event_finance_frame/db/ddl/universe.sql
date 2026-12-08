CREATE TABLE IF NOT EXISTS universe (
    snapshot_date DATE NOT NULL,
    ticker TEXT NOT NULL,

    cik TEXT NOT NULL,
    name TEXT NOT NULL,
    exchange TEXT,
    sic TEXT,
    sub_industry TEXT,

    PRIMARY KEY (snapshot_date, ticker)
);

CREATE INDEX IF NOT EXISTS idx_universe_ticker_snapshot
    ON universe (ticker, snapshot_date);
