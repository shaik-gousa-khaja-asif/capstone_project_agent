"""HTTP contract tests. The LLM is replaced by a fake client."""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import main
from app.agent import CalculatorAgent


def _tool_response(name: str, args: dict):
    call = SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )
    msg = SimpleNamespace(content=None, tool_calls=[call])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class FakeClient:
    """Returns scripted tool calls in order; records the requests."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        name, args = self.script.pop(0)
        return _tool_response(name, args)


@pytest.fixture
def client():
    return TestClient(main.app)


def use_fake(script):
    fake = FakeClient(script)
    main.agent = CalculatorAgent(client=fake, model="fake")
    return fake


# ---- /tools/evaluate_math ------------------------------------------------- #


@pytest.mark.parametrize(
    "body, status, payload",
    [
        ({"expression": "2*(3+4)"}, 200, {"result": 14}),
        ({"expression": "7/2"}, 200, {"result": 3.5}),
        ({"expression": "1/0"}, 400, {"error": "MATH_ERROR"}),
        ({"expression": "2 +"}, 400, {"error": "INVALID_EXPRESSION"}),
        ({"expression": ""}, 400, {"error": "INVALID_EXPRESSION"}),
        ({"expression": 5}, 400, {"error": "INVALID_EXPRESSION"}),
        ({"expression": None}, 400, {"error": "INVALID_EXPRESSION"}),
        ({}, 400, {"error": "INVALID_EXPRESSION"}),
        ([], 400, {"error": "INVALID_EXPRESSION"}),
        ({"expression": "__import__('os')"}, 400, {"error": "INVALID_EXPRESSION"}),
    ],
)
def test_evaluate_math(client, body, status, payload):
    r = client.post("/tools/evaluate_math", json=body)
    assert r.status_code == status
    assert r.json() == payload


def test_evaluate_math_malformed_json(client):
    r = client.post(
        "/tools/evaluate_math", content=b"{not json", headers={"Content-Type": "application/json"}
    )
    assert r.status_code == 400
    assert r.json() == {"error": "INVALID_EXPRESSION"}


# ---- /query validation & routing ---------------------------------------- #


@pytest.mark.parametrize("body", [{}, {"query": ""}, {"query": "   "}, {"query": 5}, {"query": None}, []])
def test_query_invalid_request(client, body):
    r = client.post("/query", json=body)
    assert r.status_code == 400
    assert r.json() == {"error": "INVALID_REQUEST"}


def test_query_malformed_json(client):
    r = client.post("/query", content=b"nope")
    assert r.status_code == 400
    assert r.json() == {"error": "INVALID_REQUEST"}


@pytest.mark.parametrize(
    "path, method",
    [("/", "get"), ("/foo", "post"), ("/docs", "get"), ("/query/", "post"), ("/tools/x", "post")],
)
def test_unknown_paths(client, path, method):
    r = getattr(client, method)(path)
    assert r.status_code == 404
    assert r.json()  # still JSON


def test_query_evaluate_math(client):
    use_fake([("evaluate_math", {"expression": "2*2", "unit": ""})])
    r = client.post("/query", json={"query": "What is two times two?"})
    assert r.status_code == 200
    assert r.json() == {"route": "evaluate_math", "answer": "The answer is 4."}


def test_query_non_integer_two_decimals(client):
    use_fake([("evaluate_math", {"expression": "5/2", "unit": ""})])
    r = client.post("/query", json={"query": "five divided by two"})
    assert r.json()["answer"] == "The answer is 2.50."


def test_query_math_error_routes_handle_error(client):
    use_fake([("evaluate_math", {"expression": "sqrt(-9)", "unit": ""})])
    r = client.post("/query", json={"query": "square root of minus nine"})
    assert r.json()["route"] == "handle_error"


def test_query_retry_after_invalid_expression(client):
    fake = use_fake(
        [
            ("evaluate_math", {"expression": "2 times 3", "unit": ""}),
            ("evaluate_math", {"expression": "2*3", "unit": ""}),
        ]
    )
    r = client.post("/query", json={"query": "2 times 3"})
    assert r.json() == {"route": "evaluate_math", "answer": "The answer is 6."}
    # The second call saw the tool observation.
    assert fake.calls[1]["messages"][-1]["role"] == "tool"


@pytest.mark.parametrize("route", ["out_of_scope", "handle_error"])
def test_query_direct_routes(client, route):
    use_fake([(route, {"reason": "x"})])
    r = client.post("/query", json={"query": "anything"})
    assert r.json()["route"] == route


def test_query_cached_for_reliability(client):
    fake = use_fake([("evaluate_math", {"expression": "1+1", "unit": ""})])
    a = client.post("/query", json={"query": "one plus one"}).json()
    b = client.post("/query", json={"query": "  One plus   one "}).json()
    assert a == b
    assert len(fake.calls) == 1
