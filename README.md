# Natural Language Calculator Agent

Python (FastAPI) + OpenAI tool calling. Spec: `statement.pdf`.

## Layout

| File | Purpose |
|---|---|
| `app/math_tool.py` | Safe evaluator (tokenizer + recursive-descent parser). Never uses `eval`/`sympify`. |
| `app/agent.py` | ReAct loop: LLM picks `evaluate_math` / `out_of_scope` / `handle_error`; tool computes; answer is built from the tool result. |
| `app/main.py` | HTTP contract, JSON errors, 404s, serves on 127.0.0.1 and ::1. |
| `tests/` | Offline tests (LLM mocked). |
| `scripts/smoke_queries.py` | Live routing checks against the running service. |

## Setup (Windows)

The global Python has a broken `certifi_win32` startup hook, so the venv is
created with `-S` (already done in `.venv`):

```powershell
python -S -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env      # then put your OPENAI_API_KEY in .env
```

## Run

```powershell
.\.venv\Scripts\python.exe -m pytest -q                 # offline tests
.\.venv\Scripts\python.exe -m app.main                  # serve on :8080
.\.venv\Scripts\python.exe scripts\smoke_queries.py     # in a second terminal
.\specora-eval.exe                                      # visible tests (run twice!)
.\specora-eval.exe submit                               # only when visible tests pass
```

## Design decisions

- **Precedence**: power > unary minus > `* /` > `+ -`; power is right-associative (`-2^2 = -4`, `2^3^2 = 512`, `2^-1 = 0.5`).
- **Results**: exact ints where possible; floats rounded to 15 significant digits to drop noise (`0.1+0.2 = 0.3`); whole floats returned as ints.
- **MATH_ERROR**: division by zero, `0^-n`, log ≤ 0, sqrt < 0, non-real powers, `tan(pi/2)`, overflow.
- **Determinism**: temperature 0, fixed seed, and an in-memory cache keyed by the normalized query.
- **Latency**: 10 s per model call, 13 s total budget, at most 3 ReAct steps.
- **Answer text** is generated in code: `The answer is 2.50 km.` (digits, ≥ 2 decimals for non-integers).
