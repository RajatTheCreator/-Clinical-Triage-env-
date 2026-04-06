def grade_easy(history):
    """
    Easy: Check if highest severity patient was treated first
    """
    if not history:
        return 0.0

    first_step = history[0]
    patients = first_step["patients"]

    if not patients:
        return 0.0

    highest = max(patients, key=lambda p: p.severity)

    return 1.0 if first_step["action"] == highest.id else 0.0


def grade_medium(history):
    """
    Medium: Check if agent mostly picks high severity patients
    """
    if not history:
        return 0.0

    score = 0
    valid_steps = 0

    for step in history:
        patients = step["patients"]

        if not patients:
            continue

        valid_steps += 1
        highest = max(patients, key=lambda p: p.severity)

        if step["action"] == highest.id:
            score += 1

    return score / valid_steps if valid_steps > 0 else 0.0


def grade_hard(history):
    """
    Hard: Evaluate overall efficiency (reward-based)
    """
    if not history:
        return 0.0

    total_reward = sum(step["reward"] for step in history)

    avg_reward = total_reward / len(history)

    # normalize to [0,1]
    return max(0.0, min(1.0, (avg_reward + 1) / 3))