"""Tests for Start here. They use the invented hotel's questions only."""

import pytest

from main import QUESTIONS, TASKS, plan, task_for


def test_a_number_is_regression():
    assert task_for("a number") == "regression"


def test_a_label_is_classification():
    assert task_for("one of a few labels") == "classification"


def test_unnamed_groups_are_clustering():
    assert task_for("groups that nobody has named yet") == "clustering"


def test_an_unknown_answer_is_an_error():
    with pytest.raises(ValueError, match="Unknown kind of answer: a picture"):
        task_for("a picture")


def test_the_plan_groups_the_hotel_questions():
    assert plan(QUESTIONS) == {
        "regression": [
            "What price per night will this booking pay?",
            "How many nights will this guest stay?",
        ],
        "classification": [
            "Will this booking be cancelled?",
            "Is this booking for business or for pleasure?",
        ],
        "clustering": ["What kinds of guest do we have?"],
    }


def test_every_task_is_in_the_plan_even_when_empty():
    assert plan({"Will it rain on arrival day?": "one of a few labels"}) == {
        "regression": [],
        "classification": ["Will it rain on arrival day?"],
        "clustering": [],
    }
    assert list(plan({})) == list(TASKS.values())
