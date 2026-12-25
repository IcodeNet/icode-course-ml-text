"""Start here: the questions an invented hotel asks, and the kind of machine learning that answers each one.

Run it with `python main.py`. Everything in it is invented.
"""

# The three kinds of task in Module 1. Each one is named by what its answer looks like.
TASKS = {
    "a number": "regression",
    "one of a few labels": "classification",
    "groups that nobody has named yet": "clustering",
}

# Questions that the invented Harbour View Hotel asks, each with what its answer looks like.
QUESTIONS = {
    "What price per night will this booking pay?": "a number",
    "Will this booking be cancelled?": "one of a few labels",
    "What kinds of guest do we have?": "groups that nobody has named yet",
    "How many nights will this guest stay?": "a number",
    "Is this booking for business or for pleasure?": "one of a few labels",
}


def task_for(answer: str) -> str:
    """Return the kind of task, from TASKS, whose answer looks like `answer`.

    Raise `ValueError("Unknown kind of answer: <answer>")` when `answer` is not one of the keys of TASKS.
    """
    if answer not in TASKS:
        raise ValueError(f"Unknown kind of answer: {answer}")
    return TASKS[answer]


def plan(questions: dict[str, str]) -> dict[str, list[str]]:
    """Group the questions by kind of task: {task: [questions, in the order given]}.

    Every task in TASKS is a key, in the order of TASKS, even when no question needs it.
    """
    grouped: dict[str, list[str]] = {task: [] for task in TASKS.values()}
    for question, answer in questions.items():
        grouped[task_for(answer)].append(question)
    return grouped


def main() -> None:
    for task, questions in plan(QUESTIONS).items():
        print(f"{task}:")
        for question in questions:
            print(f"  {question}")


if __name__ == "__main__":
    main()
