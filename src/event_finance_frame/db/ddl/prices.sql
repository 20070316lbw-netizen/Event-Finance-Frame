CREATE TABLE IF NOT EXISTS prices (
    date DATE NOT NULL,
    ticker TEXT NOT NULL,
    open DOUBLE PRECISION,
    high DOUBLE PRECISION,
    low DOUBLE PRECISION,
    close DOUBLE PRECISION NOT NULL,
    adj_close DOUBLE PRECISION,
    volume BIGINT,

    PRIMARY KEY (ticker, date),
    CHECK (volume >= 0)
);

-- CREATE INDEX IF NOT EXISTS idx_prices_date_ticker
--     ON prices (date, ticker);
