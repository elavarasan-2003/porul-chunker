---
title: PorulChunker Architecture Guide
author: Core Team
version: 0.1.0
---

# Architecture Overview

PorulChunker uses a Hexagonal Architecture separating domain contracts from adapters.

## Parser Layer

Parsers convert source files into an immutable `DocumentIR` sequence of structural blocks.

### Markdown Support

```python
from porul_chunker.adapters.parsers import MarkdownParser

parser = MarkdownParser()
doc = parser.parse("README.md")
```

~~~bash
pytest -v tests/unit/test_parsers.py
~~~

### Supported Formats

| Format | Extension | Extra |
| --- | --- | --- |
| Markdown | .md | core |
| HTML | .html | html |
| DOCX | .docx | docx |
| PDF | .pdf | pdf |

- Preserves fenced code blocks atomically
- Converts tables into Markdown tables
- Tracks nested heading breadcrumbs

![Architecture Diagram](diagrams/architecture.png)

## Pipeline Layer

1. Detect semantic boundaries
2. Assemble token-bounded chunks

# Conclusion

All adapters conform to `DocumentParserPort`.
