"""Val loss thấp nhất theo dataset huấn luyện (sao của thẻ ở bộ chọn dataset)."""
import json
import sqlite3

from src.services.studio_repository import _best_validation


def _db(jobs: list[tuple[str, dict, dict]]) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.execute("CREATE TABLE train_run (id TEXT, dataset_id TEXT, model_type TEXT)")
    con.execute("CREATE TABLE job (type TEXT, status TEXT, params TEXT, result TEXT)")
    con.executemany(
        "INSERT INTO train_run VALUES (?,?,?)",
        [("r1", "ds_a", "act"), ("r2", "ds_a", "act"), ("r3", "ds_b", "act"), ("r4", "ds_a", "smolvla")],
    )
    con.executemany(
        "INSERT INTO job VALUES ('validate', ?, ?, ?)", [(s, json.dumps(p), json.dumps(r)) for s, p, r in jobs]
    )
    return con


def test_keeps_lowest_loss_per_training_dataset_and_model_type():
    con = _db([
        ("succeeded", {"run": "r1", "holdout": 0.1}, {"best": {"checkpoint": "010000", "val_loss": 0.5}}),
        ("succeeded", {"run": "r2", "validation": "ds_a_val"}, {"best": {"checkpoint": "020000", "val_loss": 0.3}}),
        ("failed", {"run": "r3"}, {"best": {"val_loss": 0.1}}),
        ("succeeded", {"run": "unknown"}, {"best": {"val_loss": 0.2}}),
        ("succeeded", {"run": "r3"}, {}),
        ("succeeded", {"run": "r4", "holdout": 0.1}, {"best": {"checkpoint": "005000", "val_loss": 0.9}}),
    ])
    best = _best_validation(con)
    assert set(best) == {"ds_a"}
    assert set(best["ds_a"]) == {"act", "smolvla"}
    act = best["ds_a"]["act"]
    assert (act["run"], act["val_loss"], act["checkpoint"], act["model_type"]) == ("r2", 0.3, "020000", "act")
    # SmolVLA kept separately even though its loss is higher (not comparable with ACT)
    assert best["ds_a"]["smolvla"]["run"] == "r4"


def test_old_db_without_tables_has_no_scores():
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    assert _best_validation(con) == {}


def test_validation_scores_per_checkpoint(tmp_path):
    from src.services.studio_repository import _validation_scores

    d = tmp_path / "results" / "validation"
    d.mkdir(parents=True)
    d.joinpath("run_a.json").write_text(
        json.dumps({"scores": [{"checkpoint": "010000", "val_loss": 0.4}, {"checkpoint": "020000", "val_loss": "bad"}]}),
        encoding="utf-8",
    )
    d.joinpath("broken.json").write_text("{", encoding="utf-8")
    got = _validation_scores(tmp_path, {"run_a", "broken", "missing", "../escape", None})
    assert got == {("run_a", "010000"): 0.4}
    assert _validation_scores(None, {"run_a"}) == {}
