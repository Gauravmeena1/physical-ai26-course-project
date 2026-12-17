import pytest

from rollout.select_checkpoint import candidates, estimate, winner
from rollout.session_supervisor import schedule


def test_ties_and_neighbors():
    scores = dict.fromkeys(range(20000, 100001, 20000), 0)
    assert candidates(scores) == []
    scores.update(dict.fromkeys(scores, 1))
    assert candidates(scores) == [100000, 80000, 90000]
    scores[60000] = 3
    assert candidates(scores) == [60000, 100000, 70000]
    scores[40000] = 2
    assert candidates(scores) == [60000, 40000, 50000]
    scores[20000] = 4
    assert candidates(scores)[2] == 30000
    assert winner({30000: 7, 20000: 7}) == 30000
    assert estimate(50, 1, 60, 100, 10) == 3830


@pytest.mark.parametrize(
    "budget,score,total", [(50, 1, 53), (105, 0, 78), (105, 1, 108)]
)
def test_schedule(budget, score, total):
    from rollout.analyze_rollout import CFG

    calls = []

    def run(s, k):
        calls.append(s)
        return score

    schedule("full", run, lambda n, k: n <= budget)
    assert sum(CFG["stages"][s]["episodes"] for s in calls) == total
    with pytest.raises(TimeoutError):
        schedule("baseline", run, lambda *_: False)
