import json

from fedexp.tables import dispute_cell, load


def test_load_orders_runs_by_seed_number(tmp_path):
    for s in [10, 2, 9]:
        (tmp_path / f"x__hf__seed{s}.json").write_text(json.dumps({"seed": s}))
    assert [r["seed"] for r in load(tmp_path, "x")] == [2, 9, 10]


def test_dispute_cell_counts_over_all_runs():
    runs = [{"disputes": [[1, 3]]}] * 7 + [{"disputes": []}] * 3
    assert dispute_cell("heart_ev_a1", runs, caught=7) == "7/10 caught"
    assert dispute_cell("heart_ev_benign", runs, caught=None) == "7/10 runs"
    assert dispute_cell("heart_a1", runs, caught=None) == "--"
