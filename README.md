# porul-chunker

`porul-chunker` (`v0.1.0`) is an open-source, production-grade RAG chunking library designed with **Hexagonal Architecture (Ports & Adapters)** and the **Registry Pattern**.

## Stage 1 Status

Stage 1 provides the repository scaffold and the dependency-inverted core domain:

- **Immutable Domain IR & Output Contracts** (`porul_chunker.core.models`)
- **Validated Chunker Configuration** (`porul_chunker.core.config`)
- **Typed Domain Exception Hierarchy** (`porul_chunker.core.exceptions`)
- **Runtime-Checkable Port Protocols** (`porul_chunker.core.ports`)
- **Extension-to-Adapter Parser Registry** (`porul_chunker.core.registry`)

## Development Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

ruff check src tests
mypy src
pytest -v
```
