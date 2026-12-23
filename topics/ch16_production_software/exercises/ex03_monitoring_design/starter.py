"""Starter for Chapter 16, Exercise 3: Monitoring Design.

This is a design exercise: work on paper, then fill in ``DESIGN`` and
``RETRAINING_RULE``. ``review`` checks that your design covers the inputs, the outputs,
the accuracy and the response time, and that every signal has a limit and an action. Run::

    python scripts/run_exercise.py --chapter 16 --exercise 3 --variant starter
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Signal:
    """One row of the design: what to watch, when to raise an alarm, what to do then."""

    name: str
    watches: str  # one of "inputs", "outputs", "accuracy", "response time"
    measure: str  # how you turn it into one number
    limit: float  # raise an alarm above this number
    available: str  # when can you know it? The true diagnosis can take weeks.
    action: str  # what should a person do after the alarm?


# TODO 1: add at least one Signal for each of the four things to watch.
DESIGN: list[Signal] = []

# TODO 2: what tells you the model needs retraining, and what does not? One or two sentences.
RETRAINING_RULE = ""

# TODO 3 (optional): write the design as a class that checks one window of patients, and
# try it on simulated traffic. See solution.py.


def review(design: list[Signal], rule: str) -> list[str]:
    """Return what is still missing. An empty list means the design is complete. Provided."""
    missing = [
        f"no signal watches the {topic}"
        for topic in ("inputs", "outputs", "accuracy", "response time")
        if topic not in {signal.watches for signal in design}
    ]
    missing += [f"signal {s.name!r} has no action" for s in design if not s.action.strip()]
    missing += [f"signal {s.name!r} needs a limit above 0" for s in design if not s.limit > 0]
    if len(rule.split()) < 8:
        missing.append("the retraining rule is missing or very short")
    return missing


def main() -> None:
    print("Chapter 16, Exercise 3 (starter): monitoring design")
    missing = review(DESIGN, RETRAINING_RULE)
    for item in missing:
        print(f"  TODO: {item}")
    if not missing:
        print("The design is complete. Compare it with solution.py.")


if __name__ == "__main__":
    main()
