# Contributing

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make check
```

`make check` runs `ruff` + `mypy --strict` + `pytest --cov`. PRs are blocked until coverage stays at or above **80 %**.

## Conventions

- **Conventional commits.** `feat(cache): ...`, `fix(streaming): ...`, `docs(adr): ...`.
- **No untyped public API.** `mypy --strict` will reject it.
- **No real network in tests.** Use the `StubProvider` fixture in `tests/conftest.py`.
- **Adding a backend?** Implement the `CacheBackend` ABC and add a side-by-side test that runs the same assertions as `test_memory_backend.py`.
- **Adding a provider?** Implement `Provider`. Responses must come out in OpenAI's chat-completion shape — that's the public contract.
- **Cache key changes are first-class.** A change to `compose_key` is a hard invalidation: bump the project version and document the migration in the CHANGELOG.

## Code of conduct

Be kind. Disagreements are about the work, never about people.
