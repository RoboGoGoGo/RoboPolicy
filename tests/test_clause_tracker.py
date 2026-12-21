import pytest

from robopolicy.clause_tracker import ClauseTracker, VisibleFact, explicit_clauses


def test_parse_explicit_sequences_without_making_up_phases():
    assert explicit_clauses("Pick red and green apples, then close the drawer.") == (
        "Pick red and green apples", "close the drawer.",
    )
    assert not explicit_clauses("Pick and place the cup on a tray.")


def test_advance_only_on_second_separately_sampled_fact():
    goal = "Set the cup on the shelf. Then close the cabinet doors."
    tracker = ClauseTracker(goal, interval=8, first_check=12)
    facts = iter([VisibleFact("yes", .98), VisibleFact("unknown", 1.),
                  VisibleFact("yes", .98), VisibleFact("yes", .95)])

    def verify(_):
        return next(facts)

    assert tracker.condition(0, verify) == goal
    assert tracker.condition(12, verify) == goal
    assert tracker.condition(19, verify) == goal
    assert tracker.condition(20, verify) == goal
    assert tracker.condition(28, verify) == goal
    assert tracker.condition(36, verify) == "close the cabinet doors."
    assert tracker.events[-1]["transition"] is True
    with pytest.raises(ValueError, match="fresh"):
        tracker.condition(36, verify)
