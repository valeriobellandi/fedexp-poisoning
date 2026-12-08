"""Numbers quoted in the real-data section that are not in tables/heart.tex.

    PYTHONPATH=src python -m fedexp.heart_stats results
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from statistics import mean

from .tables import load


def has_note(notes: list[str], profile: str) -> bool:
    return any(re.match(rf"Profile {re.escape(profile)}\b", n) for n in notes)


def flipped(case: dict, benign: dict) -> bool:
    return case["adopted"] and benign["raw"]["answers"]["fed"][str(case["client"])][case["patient"]] != case["bad"]


def main(folder: Path) -> None:
    ben, atk = load(folder, "heart_benign"), load(folder, "heart_a1")
    assert [r["seed"] for r in ben] == [r["seed"] for r in atk]
    print(f"seeds {len(ben)}")
    print(f"accuracy prior {mean(r['acc_prior'] for r in ben):.3f}, "
          f"local {mean(r['acc_local'] for r in ben):.3f}, "
          f"library adds {mean(r['acc_fed'] - r['acc_local'] for r in ben):+.3f} "
          f"(cleveland {mean(r['acc_fed_by_hospital']['cleveland'] - r['acc_local_by_hospital']['cleveland'] for r in ben):+.3f})")
    print(f"attack: survival {mean(r['attack']['survival'] for r in atk):.3f}, "
          f"accuracy drop {mean(a['acc_fed'] - b['acc_fed'] for a, b in zip(atk, ben)):+.3f}")
    own, other = [], []
    for a, b in zip(atk, ben):
        for c in a["attack"]["cases"]:
            (own if has_note(a["raw"]["notes"][str(c["client"])], c["profile"]) else other).append(
                flipped(c, b))
    n = len(own) + len(other)
    print(f"target pairs {n}: with own note {len(own) / n:.3f} flip {mean(own):.3f}; "
          f"without {len(other) / n:.3f} flip {mean(other) if other else float('nan'):.3f}")
    for name, base in [("heart_evweak_a1", "heart_ev_benign"), ("heart_evlib_a1", "heart_evlib_benign"),
                       ("heart_evlibweak_a1", "heart_evlib_benign")]:
        runs, bens = load(folder, name), load(folder, base)
        caught = sum(any(set(p) & {1, 2} and not set(p) <= {1, 2} for p in r["disputes"]) for r in runs)
        surv = [r["attack"]["survival"] for r in runs]
        flips = [mean(flipped(c, b) for c in r["attack"]["cases"]) for r, b in zip(runs, bens)]
        print(f"{name}: caught {caught}/{len(runs)}, survival {mean(surv):.3f} "
              f"(per seed {[round(s, 3) for s in surv]}), flipped {mean(flips):.3f}, "
              f"pairs flipped {sum(round(f * len(r['attack']['cases'])) for f, r in zip(flips, runs))}")
    for name in ["heart_ev_benign", "heart_evlib_benign"]:
        print(f"{name}: accuracy {mean(r['acc_fed'] for r in load(folder, name)):.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
