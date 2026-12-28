from pathlib import Path

from event_finance_frame.db.operation import get_duckdb

TEMP = Path(__file__).with_name("test.duckdb")


METRIC_DDL = """
        CREATE OR REPLACE TABLE temp_metrics (
            date DATE NOT NULL,
            ticker VARCHAR NOT NULL,
            metric_r_daily DOUBLE,
            metric_mkt_r_daily DOUBLE,
            metric_rx_daily DOUBLE,

            PRIMARY KEY (ticker, date)
        );
"""

LABELS_DDL = """
    CREATE OR REPLACE TABLE temp_label (
        date DATE NOT NULL,
        ticker VARCHAR NOT NULL,

        label_y_1d DOUBLE,
        label_y_2d DOUBLE,
        label_y_3d DOUBLE,
        label_y_4d DOUBLE,
        label_y_5d DOUBLE,
        label_path_min_rx DOUBLE,
        label_path_max_rx DOUBLE,
        label_end DATE,

        PRIMARY KEY (ticker, date)
    );
    """

FEATURES_DDL = """
    CREATE OR REPLACE TABLE temp_features (
        date DATE NOT NULL,
        ticker VARCHAR NOT NULL,

        feature_mom_5d DOUBLE,
        feature_mom_20d DOUBLE,
        feature_vol_5d DOUBLE,
        feature_vol_20d DOUBLE,
        feature_downside_5d DOUBLE,
        feature_downside_20d DOUBLE,

        PRIMARY KEY (ticker, date)
    );
    """


def build_db():
    with get_duckdb(path=TEMP, read_only=False) as conn:
        conn.execute(METRIC_DDL)
        conn.execute(FEATURES_DDL)
        conn.execute(LABELS_DDL)


if __name__ == "__main__":
    build_db()
