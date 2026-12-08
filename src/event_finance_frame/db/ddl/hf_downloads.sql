CREATE TABLE IF NOT EXISTS hf_downloads (
    hf_ticker VARCHAR PRIMARY KEY,
    remote_last_modified VARCHAR,
    remote_size_bytes BIGINT,
    first_date DATE NOT NULL,
    through_date DATE NOT NULL,
    last_bar_date DATE,
    available_last_date DATE
);
