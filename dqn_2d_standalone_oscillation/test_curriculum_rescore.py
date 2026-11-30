import json
import os
import subprocess
import tempfile
import types

import curriculum
from curriculum import rescore_shortlist, select_shortlist


def _scores(values):
    names = [f"s8_ep{100 * (i + 1)}.pt" for i in range(len(values) - 1)] + ["s8_final.pt"]
    return dict(zip(names, values))


def test_top1_last0_is_the_ties_for_the_best():
    v = _scores([0.5, 0.9, 0.7, 0.9, 0.8])
    assert select_shortlist(v, 1, 0) == ["s8_ep200.pt", "s8_ep400.pt"]
    assert select_shortlist(_scores([0.5, 0.9, 0.7]), 1, 0) == ["s8_ep200.pt"]


def test_top_and_last_in_saved_order():
    v = _scores([0.50, 0.88, 0.86, 0.87, 0.85, 0.84, 0.83, 0.82])
    assert select_shortlist(v, 3, 3) == ["s8_ep200.pt", "s8_ep300.pt", "s8_ep400.pt",
                                         "s8_ep600.pt", "s8_ep700.pt", "s8_final.pt"]


def test_ties_at_the_cutoff_join():
    v = _scores([0.9, 0.8, 0.7, 0.7, 0.1])
    assert select_shortlist(v, 3, 0) == ["s8_ep100.pt", "s8_ep200.pt", "s8_ep300.pt", "s8_ep400.pt"]


def test_counts_beyond_the_history():
    v = _scores([0.3, 0.2])
    assert select_shortlist(v, 5, 0) == ["s8_ep100.pt", "s8_final.pt"]
    assert select_shortlist(v, 1, 5) == ["s8_ep100.pt", "s8_final.pt"]


def _stage(tmp, values, validation_pick):
    ckpt = os.path.join(tmp, "s8", "checkpoints")
    os.makedirs(ckpt)
    v = _scores(values)
    for name in v:
        with open(os.path.join(ckpt, name), "w") as f:
            f.write(name)
    with open(os.path.join(ckpt, "s8_best.pt"), "w") as f:
        f.write(validation_pick)
    with open(os.path.join(ckpt, "s8_optimizer_best.pt"), "w") as f:
        f.write("opt")
    record = {"best_checkpoint": validation_pick, "best_success": v[validation_pick],
              "history": [{"checkpoint": c, "success": s} for c, s in v.items()]}
    with open(os.path.join(ckpt, "s8_best.json"), "w") as f:
        json.dump(record, f)
    return ckpt


def _fake_run(rescored, calls):
    def run(cmd, **kwargs):
        calls.append(cmd)
        # The shortlist names are the arguments just before "--".
        names = cmd[cmd.index("--") - len(rescored):cmd.index("--")]
        return types.SimpleNamespace(stdout=json.dumps({c: rescored[c] for c in names}) + "\n")
    return run


def test_rescore_moves_best_to_the_winner():
    real_run = subprocess.run
    calls = []
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = _stage(tmp, [0.50, 0.88, 0.86, 0.87, 0.85], "s8_ep200.pt")
        rescored = {"s8_ep200.pt": 0.860, "s8_ep300.pt": 0.865, "s8_ep400.pt": 0.871, "s8_final.pt": 0.869}
        curriculum.subprocess.run = _fake_run(rescored, calls)
        try:
            out = rescore_shortlist(os.path.join(tmp, "s8"), "s8", 8, ["--obstacle_speed_max", "1"], 3, 1, 5000)
        finally:
            curriculum.subprocess.run = real_run
        cmd = calls[0]
        assert cmd[2:7] == [ckpt, "5000", str(curriculum.RESCORE_SEED), "8", "s8_ep200.pt"]
        assert cmd[-3:] == ["--", "--obstacle_speed_max", "1"]
        assert out["winner"] == "s8_ep400.pt" and out["selected_by_validation"] == "s8_ep200.pt"
        with open(os.path.join(ckpt, "s8_best.pt")) as f:
            assert f.read() == "s8_ep400.pt"
        assert not os.path.exists(os.path.join(ckpt, "s8_optimizer_best.pt"))
        with open(os.path.join(ckpt, "s8_best.json")) as f:
            record = json.load(f)
        # best_success stays the validation score of the winner, not its rescored score.
        assert record["best_checkpoint"] == "s8_ep400.pt" and record["best_success"] == 0.87
        assert record["rescore"]["shortlist"] == ["s8_ep200.pt", "s8_ep300.pt", "s8_ep400.pt", "s8_final.pt"]


def test_validation_pick_that_wins_keeps_its_optimizer_state():
    real_run = subprocess.run
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = _stage(tmp, [0.50, 0.88, 0.86, 0.87, 0.85], "s8_ep200.pt")
        rescored = {"s8_ep200.pt": 0.880, "s8_ep300.pt": 0.865, "s8_ep400.pt": 0.871, "s8_final.pt": 0.869}
        curriculum.subprocess.run = _fake_run(rescored, [])
        try:
            out = rescore_shortlist(os.path.join(tmp, "s8"), "s8", 8, [], 3, 1, 5000)
        finally:
            curriculum.subprocess.run = real_run
        assert out["winner"] == "s8_ep200.pt"
        assert os.path.exists(os.path.join(ckpt, "s8_optimizer_best.pt"))


def test_single_candidate_is_left_alone():
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = _stage(tmp, [0.5, 0.9, 0.7], "s8_ep200.pt")
        assert rescore_shortlist(os.path.join(tmp, "s8"), "s8", 8, [], 1, 0, 5000) is None
        with open(os.path.join(ckpt, "s8_best.json")) as f:
            assert "rescore" not in json.load(f)


if __name__ == "__main__":
    test_top1_last0_is_the_ties_for_the_best()
    test_top_and_last_in_saved_order()
    test_ties_at_the_cutoff_join()
    test_counts_beyond_the_history()
    test_rescore_moves_best_to_the_winner()
    test_validation_pick_that_wins_keeps_its_optimizer_state()
    test_single_candidate_is_left_alone()
    print("ok")
