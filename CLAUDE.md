# CLAUDE.md

Natural language calculator agent: a FastAPI service that answers plain-English
arithmetic questions. An OpenAI model only routes each query; `app/math_tool.py`
computes every number. Graded by `specora-eval.exe` against http://localhost:8080.

Fuller background (approach, architecture diagram): https://claude.ai/artifact/2ZVhUJWmLmSoRQUht9fAZd

## Layout

- `app/main.py`: HTTP contract. `POST /tools/evaluate_math` -> `{"result": number}`,
  `POST /query` -> `{"route", "answer"}`; JSON errors (`INVALID_EXPRESSION`,
  `MATH_ERROR`, `INVALID_REQUEST`, `MODEL_UNAVAILABLE` 503, `NOT_FOUND`). Serves 127.0.0.1 and ::1.
- `app/agent.py`: ReAct loop. `tool_choice="required"` forces one of
  `evaluate_math` / `out_of_scope` / `handle_error`; max 3 steps; `INVALID_EXPRESSION`
  is fed back to the model to retry. Per-query cache + lock for repeatable output.
- `app/math_tool.py`: tokenizer + recursive-descent parser over a whitelist.
- `tests/`: offline tests (model mocked). `scripts/smoke_queries.py`: live routing checks.

## Rules that must hold

- Never use `eval`, `exec`, `compile` or `sympy.sympify` on expressions.
- The model never produces a number: the answer text is built in code from the
  evaluator result (`The answer is 2.50 km.`, non-integers get at least 2 decimals).
- Precedence: power > unary minus > `* /` > `+ -`; power is right-associative (`-2^2 = -4`).
- Only allowed outside facts: 1 mile = 1.609344 km, 1 hour = 60 min, 1 min = 60 s.
  Anything else (days, currency, distances) routes to `out_of_scope`.
- Latency: 10 s per model call, 13 s total (the contract allows 15 s).
- When changing routing rules in `SYSTEM_PROMPT`, add a matching example there and a test.

## Commands (Windows, PowerShell, from this folder)

```powershell
.\.venv\Scripts\python.exe -m pytest -q                 # offline tests: run after every change
.\.venv\Scripts\python.exe -m app.main                  # serve on :8080
.\.venv\Scripts\python.exe scripts\smoke_queries.py     # live; run twice, output must match
.\specora-eval.exe                                      # visible tests
```

The venv was created with `python -S` because the global Python's `certifi_win32`
startup hook is broken. Config comes from `.env` (see `.env.example`).

## Do not

- Run `.\specora-eval.exe submit` unless the user asks: only 5 submissions per
  problem, and an attempt is spent the moment the run starts.
- Commit `.env` (API key), `statement.pdf` (contest spec, kept local) or
  `specora-eval.exe`. All three are gitignored.
