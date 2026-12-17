def winner(scores):
    return max(scores, key=lambda k: (scores[k], k))


def candidates(scores):
    if not any(scores.values()):
        return []
    first = winner(scores)
    second = winner({k: v for k, v in scores.items() if k != first})
    neighbor = winner({k: v for k, v in scores.items() if abs(k - first) == 20000})
    return [first, second, (first + neighbor) // 2]


def estimate(episodes, launches, episode_s, startup_s, backup_s, contingency=1.2):
    return contingency * (episodes * episode_s + launches * startup_s) + backup_s * (
        launches + (episodes + 4) // 5
    )
