"""Event-local stable routing. Inputs must follow manifest order."""
import numpy as np

EXPERT = 39_114_190_336
PAIR_EXPERT = 71_060_315_136
SCREEN = 502_030_336

def select(event, entropy, percent=20, cost=EXPERT, equal_cap=False):
    event, entropy = np.asarray(event), np.asarray(entropy, dtype=float)
    if event.ndim != 1 or entropy.shape != event.shape or not np.isfinite(entropy).all():
        raise ValueError("Expected one finite entropy per tile")
    if not 0 <= percent <= 100 or cost <= 0:
        raise ValueError("Invalid budget")
    selected = []
    for group in np.unique(event):
        ids = np.flatnonzero(event == group)
        k = int(len(ids) * percent // 100)
        if equal_cap:
            budget = len(ids) * SCREEN + k * EXPERT
            k = min(len(ids), (budget - len(ids) * SCREEN) // cost)
        selected.extend(ids[np.argsort(-entropy[ids], kind="stable")[:k]])
    return np.array(selected, dtype=int)

def macro(event, counts):
    scores = []
    for group in np.unique(event):
        tp, fp, fn = counts[event == group, :3].sum(axis=0)
        scores.append(100 * tp / (tp + fp + fn))
    return float(np.mean(scores))
