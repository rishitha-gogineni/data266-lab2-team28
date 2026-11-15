"""Deterministic comparison arithmetic: operands are level values, not stated differences."""
from part1.graph import compute_comparison
from part1.memory import ConversationMemory


def test_difference_uses_levels_not_stated_difference():
    m = ConversationMemory("c")
    a = compute_comparison("Unemployment rose by 0.2 percentage points from 2009 to 2010 (9.3% in 2009 to 9.6% in 2010).",
                           "How much did unemployment change from 2009 to 2010?", {"operation": "difference"}, m, "answered")
    assert "0.3 percentage points" in a and "9.4" not in a


def test_override_operand():
    m = ConversationMemory("c")
    m.add_override("Suppose for our discussion the 2009 balance was -12.0% instead.", ["2009", "-12.0"])
    a = compute_comparison("The documents report -10.1% for 2009. That would be 2.9 percentage points worse than the 2008 balance of -3.2%.",
                           "How much worse than the 2008 balance would that be?", {"operation": "difference"}, m, "session_override")
    assert "8.8 percentage points" in a
