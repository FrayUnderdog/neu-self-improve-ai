from agent import AgentFlow, parse_plan


class FakeGenerator:

    def __init__(self):
        self.responses = iter([
            "SEARCH: Find the creator of Python",
            "Python programming language creator",
            "CONTINUE",
            "SEARCH: Find Guido van Rossum birthplace",
            "Guido van Rossum birthplace",
            "STOP",
            "Netherlands",
        ])

    def __call__(self, **kwargs):
        return {
            "text": next(self.responses),
            "prompt_ids": [1, 2, 3],
            "completion_ids": [4, 5],
        }


def fake_search(query):
    if "creator" in query.lower():
        return "Python was created by Guido van Rossum."

    return "Guido van Rossum was born in Haarlem, Netherlands."


def test_agent():
    agent = AgentFlow(
        generate=FakeGenerator(),
        search=fake_search,
        max_turns=3,
    )

    result = agent.solve(
        "In which country was Python's creator born?"
    )

    assert result["answer"] == "Netherlands"
    assert result["turns"] == 2
    assert result["search_count"] == 2

    assert len(result["trace"]) == 2
    assert len(result["planner_actions"]) == 2

    assert (
        result["trace"][0]["verification"]
        == "CONTINUE"
    )

    assert (
        result["trace"][1]["verification"]
        == "STOP"
    )

    print("AgentFlow orchestration test passed.")


def test_parser():
    assert parse_plan("SEARCH: Python creator") == (
        "SEARCH", "Python creator"
    )

    assert parse_plan("REASON: Compare facts") == (
        "REASON", "Compare facts"
    )

    assert parse_plan("invalid") == (None, "")

    print("Planner parser tests passed.")


if __name__ == "__main__":
    test_parser()
    test_agent()
    print("All tests passed.")
