-- sp500 指数
CREATE TABLE IF NOT EXISTS sp500_index (
    date DATE PRIMARY KEY,
    close DOUBLE NOT NULL CHECK (close > 0)
);
