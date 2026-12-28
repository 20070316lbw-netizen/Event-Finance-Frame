import json
from datetime import UTC, date, datetime
from zipfile import ZipFile

import duckdb
import pandas as pd
import pytest

from event_finance_frame.sec import FactStore, balance, disclosure_status


def fact(value, filed="2024-02-01", accn="a", **extra):
    return dict(
        val=value,
        filed=filed,
        end="2023-12-31",
        accn=accn,
        form="10-K" if accn == "a" else "10-K/A",
        **extra,
    )


def document(**tags):
    return json.dumps(
        {
            "cik": 1,
            "entityName": "Test",
            "facts": {
                "us-gaap": {
                    tag: {"units": {"USD": items}} for tag, items in tags.items()
                }
            },
        }
    )


@pytest.fixture
def store():
    with duckdb.connect() as conn:
        yield FactStore(conn)


def test_vintages(store, tmp_path):
    path = tmp_path / "CIK0000000001.json"
    first = datetime(2024, 2, 2, tzinfo=UTC)
    later = datetime(2024, 4, 1, tzinfo=UTC)
    path.write_text(document(Assets=[fact(100)]))
    assert store.ingest(path, loaded_at=first) == 1
    path.write_text(document(Assets=[fact(100), fact(108, "2024-03-01", "b")]))
    assert store.ingest(path, loaded_at=later) == 1
    assert store.ingest(path) == 0
    day = date(2024, 3, 2)
    assert store.snapshot(1, as_of=date(2024, 2, 1)).empty
    assert store.snapshot(1, as_of=date(2024, 3, 1)).value.tolist() == [100]
    assert store.snapshot(1, as_of=day, known_at=first).value.tolist() == [100]
    assert store.snapshot(1, as_of=day).value.tolist() == [108]
    assert store.snapshot(1, as_of=day, history=True).value.tolist() == [100, 108]


def test_zip_and_scope(store, tmp_path):
    path = tmp_path / "sample.zip"
    with ZipFile(path, "w") as z:
        z.writestr(
            "CIK0000000001.json",
            document(
                Assets=[fact(100)],
                Liabilities=[fact(60)],
                Capital=[fact(40)],
                Revenue=[fact(1, start="2023-01-01"), fact(2, start="2023-10-01")],
            ),
        )
    assert store.ingest(path, cik=1) == 5
    d = store.snapshot(
        1, as_of=date(2024, 3, 1), aliases={"Capital": "StockholdersEquity"}
    )
    assert len(d) == 5
    assert balance(d)[0]["gap"] == 0
    assert d.source.str.endswith("#CIK0000000001.json").all()


def test_conflict_and_identity(store, tmp_path):
    path = tmp_path / "facts.json"
    path.write_text(document(Assets=[fact(100), fact(101)]))
    with pytest.raises(ValueError, match="CIK"):
        store.ingest(path, cik=2)
    assert store.ingest(path) == 2
    d = store.snapshot(1, as_of=date(2024, 3, 1))
    assert d.conflict.all()
    assert balance(d)[0]["status"] == "conflict"


def test_missing():
    args = {"as_of": date(2024, 2, 1), "present": False}
    assert disclosure_status(**args) == "unknown"
    assert disclosure_status(**args, applicable=False) == "not_applicable"
    assert disclosure_status(**args, expected_on=date(2024, 2, 2)) == "not_due"
    assert (
        disclosure_status(**args, expected_on=date(2024, 1, 1), applicable=True)
        == "undisclosed"
    )


def load_facts(store, tmp_path, **tags):
    path = tmp_path / "sample.json"
    path.write_text(document(**tags))
    store.ingest(path)


def test_partial_amendment_panel(store, tmp_path):
    load_facts(
        store,
        tmp_path,
        Assets=[fact(100), fact(120, "2024-04-01", "b")],
        Liabilities=[fact(60)],
        StockholdersEquity=[fact(40)],
    )
    days = pd.to_datetime(["2024-04-02", "2024-02-01", "2024-04-01", "2024-04-02"])
    panel = store.snapshot([1, "0000000001"], as_of=days, concepts="Assets")
    assert panel.value.tolist() == [100, 120]
    assert panel.vintage.tolist() == [1, 1]
    assert store.history(1, concepts="Assets").vintage.tolist() == [2, 1]
    assert store.history(1, accn="b", as_of="2024-04-01").empty
    assert store.history(1, accn="b").value.tolist() == [120]
    checks = balance(store.snapshot(1, as_of=days))
    assert [x["status"] for x in checks] == ["balanced", "incomplete", "incomplete"]
    strict = store.factor(1, as_of=days)
    latest = store.factor(1, as_of=days, policy="latest")
    assert strict.status.tolist() == ["no_data", "ok", "ok"]
    assert strict.value.iloc[1:].tolist() == [0.6, 0.6]
    assert latest.value.iloc[1:].tolist() == [0.6, 0.5]
    assert latest.numerator_accn.iloc[-1] == "a"
    assert latest.denominator_accn.iloc[-1] == "b"
    assert strict.numerator_accn.iloc[-1] == strict.denominator_accn.iloc[-1] == "a"
    stmt = store.statement(1, concepts=["Assets", "Liabilities"])
    assert stmt.accn.tolist() == ["a", "b"]
    assert stmt.Assets.tolist() == [100, 120]
    assert pd.isna(stmt.Liabilities.iloc[-1])


def test_late_revision_does_not_roll_back_period(store, tmp_path):
    def quarter(val):
        return {**fact(val, "2024-05-01", "q"), "end": "2024-03-31"}

    load_facts(
        store,
        tmp_path,
        Assets=[fact(100), quarter(150), fact(120, "2024-06-01", "b")],
        Debt=[fact(60), quarter(30), fact(72, "2024-06-01", "b")],
    )
    options = {"as_of": "2024-06-02", "aliases": {"Debt": "Liabilities"}}
    current = store.factor([1, 2], **options)
    assert current.status.tolist() == ["ok", "no_data"]
    assert current.value.iloc[0] == 0.2
    assert current.denominator_accn.iloc[0] == "q"
    old = store.factor(1, period_end="2023-12-31", **options)
    assert old.value.iloc[0] == 0.6
    assert old.denominator_accn.iloc[0] == "b"


def test_conflicting_amounts_and_zero_denominator(store, tmp_path):
    load_facts(
        store,
        tmp_path,
        Assets=[fact(0), fact(100, "2024-03-01", "b"), fact(120, "2024-03-01", "b")],
        Liabilities=[fact(10), fact(12, "2024-03-01", "b")],
    )
    days = ["2024-02-02", "2024-03-02"]
    result = store.factor(1, as_of=days)
    assert result.status.tolist() == ["zero_denominator", "conflict"]
    assert result.value.isna().all()
    stmt = store.statement(1, accn="b")
    assert stmt.conflicts.iloc[0] == 1
    assert pd.isna(stmt.Assets.iloc[0])
    rows = store.snapshot(1, as_of=days, concepts="Assets")
    assert rows.conflict.tolist() == [False, True, True]


def test_separate_filings_and_duration(store, tmp_path):
    load_facts(
        store,
        tmp_path,
        Assets=[fact(100), fact(101, start="2023-01-01")],
        Liabilities=[fact(20, accn="c")],
    )
    assert store.factor(1, as_of="2024-02-02").status.iloc[0] == "incomplete"
    assert store.factor(1, as_of="2024-02-02", policy="latest").value.iloc[0] == 0.2
    assert len(store.statement(1, accn="a")) == 2


def test_known_at_and_read_only(tmp_path):
    path = tmp_path / "sec.duckdb"
    source = tmp_path / "facts.json"
    source.write_text(document(Assets=[fact(10)], Liabilities=[fact(3)]))
    cut = datetime(2024, 4, 1, tzinfo=UTC)
    with duckdb.connect(path) as conn:
        FactStore(conn).ingest(source, loaded_at=cut)
    with duckdb.connect(path, read_only=True) as conn:
        store = FactStore(conn)
        before = datetime(2024, 3, 1, tzinfo=UTC)
        assert store.history(1, known_at=before).empty
        assert store.statement(1, known_at=before).empty
        assert (
            store.factor(1, as_of="2024-02-02", known_at=before).status.iloc[0]
            == "no_data"
        )
        assert store.factor(1, as_of="2024-02-02", known_at=cut).value.iloc[0] == 0.3


def test_repeated_disclosure_and_ties(store, tmp_path):
    load_facts(
        store,
        tmp_path,
        Assets=[
            fact(100),
            fact(100, "2024-03-01", "b"),
            fact(101, "2024-04-01", "c"),
            fact(102, "2024-04-01", "d"),
            fact(100, "2024-05-01", "e"),
            fact(120, "2024-06-01", "f"),
        ],
    )
    assert store.history(1).change_type.tolist() == [
        "first",
        "repeated",
        "conflict",
        "conflict",
        "prior_conflict",
        "changed",
    ]
    # 批量查询中的早期截面与逐日查询一致，不泄露下一次披露时间。
    days = ["2024-03-01", "2024-04-02", "2024-05-02", "2024-06-02"]
    batch = store.snapshot(1, as_of=days)
    assert "next_filed" not in batch
    for day, group in batch.groupby("as_of"):
        pd.testing.assert_frame_equal(
            group.reset_index(drop=True), store.snapshot(1, as_of=day)
        )
