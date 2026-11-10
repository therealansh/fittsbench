import sqlite3

import pytest

from fittsbench._types import GateFailure
from fittsbench.touchml import inspect_database, summary


def _database(path):
    with sqlite3.connect(path) as con:
        con.execute("""create table trials (
            id integer primary key, trialMode integer, sessionIndex integer,
            inputStyle integer, surfaceX integer, surfaceY integer, surfaceW integer,
            surfaceH integer, screenW integer, screenH integer, subjectID integer)""")
        con.execute("""create table taps (
            id integer primary key, targetX integer, targetY integer, targetW integer,
            targetH integer, touchDownX integer, touchDownY integer, touchUpX integer,
            touchUpY integer, hit integer, timeDown integer, timeUp integer, trialID integer)""")
        con.execute("insert into trials values (1,3,0,0,0,0,1080,1701,1080,1776,7)")
        con.executemany(
            "insert into taps values (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(1,100,100,69,122,101,99,102,98,1,10,20,1),
             (2,100,100,69,122,101,99,110,95,0,30,40,1)],
        )


def test_touchml_schema_and_summary(tmp_path):
    path = tmp_path / "touches.sqlite"
    _database(path)
    info = inspect_database(path)
    assert info["n_taps"] == 2
    assert info["schema_has_target_size"]
    row = summary(path).iloc[0]
    assert row["posture"] == "thumb"
    assert row["target_type"] == "key"
    assert row["observed_hit_rate"] == pytest.approx(0.5)
    assert row["mean_x_offset_px"] == pytest.approx(6.0)


def test_touchml_rejects_an_incomplete_schema(tmp_path):
    path = tmp_path / "bad.sqlite"
    with sqlite3.connect(path) as con:
        con.execute("create table trials (id integer)")
        con.execute("create table taps (id integer)")
    with pytest.raises(GateFailure, match="missing"):
        inspect_database(path)
