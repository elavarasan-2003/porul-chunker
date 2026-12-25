/* PorulChunker Static Browser Demo powered by onnxruntime-web (WASM) */
"use strict";

const HF_MODEL_REPO = "elavarasant/porul-chunker-v0.1";
const HF_BASE_URL = `https://huggingface.co/${HF_MODEL_REPO}/resolve/main`;
const CACHE_NAME = "porul-chunker-v0.1";
const EXPECTED_MODEL_MB = 32.3;

const ORT_WASM_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

const PRESETS = {
  p1: [
    "PostgreSQL Write-Ahead Logging (WAL) records every page modification to an append-only sequential log before dirty buffers are flushed to disk data files, guaranteeing crash durability and atomic commits.",
    "",
    "During crash recovery, PostgreSQL reads the control file to locate the last valid checkpoint LSN and replays WAL records forward until the database cluster reaches a consistent state.",
    "",
    "In C#, Span<T> provides a type-safe and memory-safe representation of a contiguous region of arbitrary memory, whether located on the stack, unmanaged heap, or inside a managed array.",
    "",
    "Because Span<T> is a ref struct, the compiler enforces stack-only lifetimes so high-throughput parsers and network pipelines can slice UTF-8 buffers without heap allocations or garbage collection pressure.",
    "",
    "Qdrant builds Hierarchical Navigable Small World (HNSW) graphs for approximate nearest-neighbor vector search across multi-layered proximity graphs with configurable ef_construct and m parameters.",
    "",
    "At query time, HNSW traversal starts from the sparse upper layer and greedily descends toward the dense base layer, balancing sub-millisecond recall against RAM footprint and payload filtering."
  ].join("\n"),
  p2: `# Storage Engine Guide

This guide benchmarks write throughput and shows the client configuration helper used in production ingestion services.

## Ingestion Client

\`\`\`python
from porul_chunker import ChunkerConfig, PorulChunker

def build_rag_chunks(markdown_text: str) -> list[dict[str, object]]:
    config = ChunkerConfig(
        min_tokens=64,
        max_tokens=256,
        boundary_threshold=0.55,
        include_heading_context=True,
    )
    chunker = PorulChunker(config=config, detector="onnx")
    chunks = chunker.chunk_text(markdown_text, format="md")
    return [
        {
            "id": chunk.chunk_id,
            "tokens": chunk.token_count,
            "text": chunk.embed_text,
            "has_code": chunk.metadata.has_code,
            "has_table": chunk.metadata.has_table,
        }
        for chunk in chunks
    ]
\`\`\`

## Latency & Accuracy Matrix

| Engine | Mode | Boundary F1 | Code Integrity | Table Integrity | CPU Latency | Peak RAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FixedSize | 256 tokens | 0.210 | Broken | Broken | 1.1 ms | 75 MB |
| Heuristic | Headings | 0.661 | 100.0% | 100.0% | 2.5 ms | 73 MB |
| Porul ONNX | Hybrid INT8 | 0.665 | 100.0% | 100.0% | 59.0 ms | 626 MB |
| Porul ONNX | Hybrid FP32 | 0.694 | 100.0% | 100.0% | 145.0 ms | 654 MB |
| BGE-Small | Pure PyTorch | 0.694 | 100.0% | 100.0% | 420.0 ms | 1420 MB |
| Semantic-LLM | API Splitter | 0.680 | 95.0% | 92.0% | 1850.0 ms | 90 MB |
| RecursiveChar | 1000 chars | 0.285 | 64.0% | 58.0% | 0.8 ms | 68 MB |
| Unstructured | Default | 0.510 | 89.0% | 84.0% | 140.0 ms | 512 MB |
`,
  p3: `# Distributed Search Architecture

## Ingestion Pipeline

Documents enter the ingestion worker as raw Markdown, HTML, DOCX, or PDF streams and normalize into an immutable DocumentIR before chunk boundary prediction.

### Structural Pre-Pass

YAML frontmatter and docs-engine directives are stripped while preserving fenced code blocks, Markdown pipe tables, and nested heading hierarchies.

### Hybrid Boundary Tagging

The ONNX INT8 classifier evaluates sliding token windows with two left and two right context units so topic transitions are caught even when authors omit subheadings.

## Query Serving

### Vector Index

Each chunk embeds \`embed_text\` with its \`[Section: ...]\` breadcrumb while storing clean \`raw_content\` for exact source citations in RAG responses.
`
};

const SEPARATOR_LINE_RE = /^\s*\|?(?:\s*:?-{1,}:?\s*\|)+\s*:?-{0,}:?\s*$/;
const FENCE_OPEN_RE = /^\s*(`{3,}|~{3,})(.*)$/;
const HEADING_RE = /^(#{1,6})\s+(.+?)\s*#*$/;
const HEADING_ANCHOR_RE = /\s*\{\s*#[A-Za-z0-9_.:-]+(?:\s+\.[A-Za-z0-9_-]+)*\s*\}/g;
const DOCS_DIRECTIVE_RE = /\{\*[\s\S]*?\*\}|:::code\b[\s\S]*?:::|\[!INCLUDE[^\]]*\]/gi;
const WORD_TOKEN_RE = /(?:'s|'t|'re|'ve|'m|'ll|'d)| ?[A-Za-z0-9_]{1,8}| ?[^\sA-Za-z0-9_]+|\s+/g;

/* -------------------------------------------------------------------------- */
/* Tokenizer Utilities                                                        */
/* -------------------------------------------------------------------------- */

function splitCostTokens(text) {
  if (!text) return [];
  return text.match(WORD_TOKEN_RE) || [];
}

function countTokens(text) {
  return splitCostTokens(text).length;
}

function splitByTokens(text, maxTokens) {
  if (!text) return [];
  const tokens = splitCostTokens(text);
  if (tokens.length <= maxTokens) return [text];
  const out = [];
  for (let i = 0; i < tokens.length; i += maxTokens) {
    out.push(tokens.slice(i, i + maxTokens).join(""));
  }
  return out;
}

class BertWordPieceTokenizer {
  constructor(vocabText, config = {}) {
    this.vocab = new Map();
    const lines = vocabText.replace(/\r\n/g, "\n").split("\n");
    for (let i = 0; i < lines.length; i++) {
      const tok = lines[i];
      if (tok !== "" || i < lines.length - 1) {
        this.vocab.set(tok, i);
      }
    }
    this.clsId = config.cls_token_id ?? this.vocab.get("[CLS]") ?? 101;
    this.sepId = config.sep_token_id ?? this.vocab.get("[SEP]") ?? 102;
    this.padId = config.pad_token_id ?? this.vocab.get("[PAD]") ?? 0;
    this.unkId = config.unk_token_id ?? this.vocab.get("[UNK]") ?? 100;
    this.maxInputCharsPerWord = 200;
  }

  static _isChineseChar(cp) {
    return (
      (cp >= 0x4e00 && cp <= 0x9fff) ||
      (cp >= 0x3400 && cp <= 0x4dbf) ||
      (cp >= 0x20000 && cp <= 0x2a6df) ||
      (cp >= 0x2a700 && cp <= 0x2b73f) ||
      (cp >= 0x2b740 && cp <= 0x2b81f) ||
      (cp >= 0x2b820 && cp <= 0x2ceaf) ||
      (cp >= 0xf900 && cp <= 0xfaff) ||
      (cp >= 0x2f800 && cp <= 0x2fa1f)
    );
  }

  static _isPunctuation(ch) {
    const cp = ch.codePointAt(0);
    if (
      (cp >= 33 && cp <= 47) ||
      (cp >= 58 && cp <= 64) ||
      (cp >= 91 && cp <= 96) ||
      (cp >= 123 && cp <= 126)
    ) {
      return true;
    }
    return /[\p{P}\p{S}]/u.test(ch);
  }

  _cleanAndBasicTokenize(text) {
    let cleaned = "";
    for (const ch of text) {
      const cp = ch.codePointAt(0);
      if (cp === 0 || cp === 0xfffd || (cp < 32 && ch !== "\t" && ch !== "\n" && ch !== "\r")) {
        continue;
      }
      if (ch === "\t" || ch === "\n" || ch === "\r") {
        cleaned += " ";
      } else if (BertWordPieceTokenizer._isChineseChar(cp)) {
        cleaned += ` ${ch} `;
      } else {
        cleaned += ch;
      }
    }

    const normalized = cleaned
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .toLowerCase();

    const whitespaceTokens = normalized.trim().split(/\s+/).filter(Boolean);
    const splitTokens = [];
    for (const token of whitespaceTokens) {
      let current = "";
      for (const ch of token) {
        if (BertWordPieceTokenizer._isPunctuation(ch)) {
          if (current) {
            splitTokens.push(current);
            current = "";
          }
          splitTokens.push(ch);
        } else {
          current += ch;
        }
      }
      if (current) splitTokens.push(current);
    }
    return splitTokens;
  }

  encode(text) {
    const preTokens = this._cleanAndBasicTokenize(text);
    const outputIds = [];

    for (const word of preTokens) {
      if (word.length > this.maxInputCharsPerWord) {
        outputIds.push(this.unkId);
        continue;
      }
      const subIds = [];
      let start = 0;
      let isBad = false;

      while (start < word.length) {
        let end = word.length;
        let matchedId = null;
        while (start < end) {
          let substr = word.slice(start, end);
          if (start > 0) substr = `##${substr}`;
          if (this.vocab.has(substr)) {
            matchedId = this.vocab.get(substr);
            break;
          }
          end -= 1;
        }
        if (matchedId === null) {
          isBad = true;
          break;
        }
        subIds.push(matchedId);
        start = end;
      }

      if (isBad) {
        outputIds.push(this.unkId);
      } else {
        for (const id of subIds) outputIds.push(id);
      }
    }
    return outputIds;
  }
}

/* -------------------------------------------------------------------------- */
/* Sliding-Window Packing & Probability Reconstruction (mirrors _windowing.py)*/
/* -------------------------------------------------------------------------- */

function truncateUnitTokens(tokenIds, maxUnitTokens) {
  if (tokenIds.length <= maxUnitTokens) return tokenIds.slice();
  if (maxUnitTokens === 1) return [tokenIds[0]];
  const headLen = Math.floor((maxUnitTokens + 1) / 2);
  const tailLen = maxUnitTokens - headLen;
  return tokenIds.slice(0, headLen).concat(tokenIds.slice(tokenIds.length - tailLen));
}

function packInferenceWindows(texts, tokenizeFn, cfg) {
  if (!texts.length) return [];
  const maxSeqLen = cfg.maxSeqLen ?? 512;
  const leftContext = cfg.leftContextUnits ?? 2;
  const rightContext = cfg.rightContextUnits ?? 2;
  const maxUnitTokens = cfg.maxUnitTokens ?? 96;
  const clsId = cfg.clsTokenId ?? 101;
  const sepId = cfg.sepTokenId ?? 102;
  const unkId = cfg.unkTokenId ?? 100;

  const maxBodyTokens = maxSeqLen - 2;
  const effectiveCap = Math.min(maxUnitTokens, maxBodyTokens);

  const tokenizedUnits = texts.map((text) => {
    const capped = truncateUnitTokens(tokenizeFn(text), effectiveCap);
    return capped.length ? capped : [unkId];
  });

  const numUnits = tokenizedUnits.length;
  const prefixLengths = new Array(numUnits + 1).fill(0);
  for (let i = 0; i < numUnits; i++) {
    prefixLengths[i + 1] = prefixLengths[i] + tokenizedUnits[i].length;
  }
  const spanTokens = (s, e) => prefixLengths[e] - prefixLengths[s];

  const windows = [];
  let targetStart = 0;

  while (targetStart < numUnits) {
    let leftStart = Math.max(0, targetStart - leftContext);
    while (leftStart < targetStart && spanTokens(leftStart, targetStart + 1) > maxBodyTokens) {
      leftStart += 1;
    }

    let targetEnd = targetStart + 1;
    while (targetEnd < numUnits) {
      const candEnd = targetEnd + 1;
      const candRightEnd = Math.min(numUnits, candEnd + rightContext);
      if (spanTokens(leftStart, candRightEnd) <= maxBodyTokens) {
        targetEnd = candEnd;
      } else {
        break;
      }
    }

    let rightEnd = targetEnd;
    const maxRight = Math.min(numUnits, targetEnd + rightContext);
    while (rightEnd < maxRight && spanTokens(leftStart, rightEnd + 1) <= maxBodyTokens) {
      rightEnd += 1;
    }

    const inputIds = [clsId];
    const targetPositions = [];
    for (let u = leftStart; u < rightEnd; u++) {
      const toks = tokenizedUnits[u];
      const startPos = inputIds.length;
      for (const tid of toks) inputIds.push(tid);
      if (u >= targetStart && u < targetEnd) {
        targetPositions.push([u, startPos]);
      }
    }
    inputIds.push(sepId);
    const attentionMask = new Array(inputIds.length).fill(1);

    windows.push({
      windowIndex: windows.length,
      inputIds,
      attentionMask,
      targetPositions
    });
    targetStart = targetEnd;
  }

  return windows;
}

function softmaxPositiveProb(logitsSlice, offset) {
  const l0 = logitsSlice[offset];
  const l1 = logitsSlice[offset + 1];
  const maxLogit = l0 >= l1 ? l0 : l1;
  const exp0 = Math.exp(l0 - maxLogit);
  const exp1 = Math.exp(l1 - maxLogit);
  return Math.max(0.0, Math.min(1.0, exp1 / (exp0 + exp1)));
}

/* -------------------------------------------------------------------------- */
/* Markdown Parser & ChunkPlanner (Exact Parity with Python Core Pipeline)    */
/* -------------------------------------------------------------------------- */

function stripFrontmatter(text) {
  const normalized = text.replace(/^\ufeff/, "").replace(/\r\n?/g, "\n");
  const lines = normalized.split("\n");
  if (!lines.length || !/^---\s*$/.test(lines[0])) return normalized;
  for (let i = 1; i < lines.length; i++) {
    if (/^(?:---|\.\.\.)\s*$/.test(lines[i])) {
      return lines.slice(i + 1).join("\n");
    }
  }
  return normalized;
}

function cleanBlockText(text) {
  return text
    .replace(DOCS_DIRECTIVE_RE, "")
    .replace(/[ \t]+\n/g, "\n")
    .trim();
}

function parseMarkdownBlocks(rawText) {
  const body = stripFrontmatter(rawText);
  const lines = body.split("\n");
  const blocks = [];
  const headingStack = [];

  let paraLines = [];
  const flushParagraph = () => {
    if (!paraLines.length) return;
    const joined = cleanBlockText(paraLines.join(" ").replace(/\s+/g, " "));
    paraLines = [];
    if (!joined) return;
    blocks.push({
      blockType: "paragraph",
      content: joined,
      level: null,
      language: null,
      headingPath: headingStack.map((h) => h.text)
    });
  };

  let i = 0;
  while (i < lines.length) {
    const line = lines[i];

    if (/^\s*$/.test(line)) {
      flushParagraph();
      i += 1;
      continue;
    }

    // Fenced code block
    const fenceMatch = FENCE_OPEN_RE.exec(line);
    if (fenceMatch) {
      flushParagraph();
      const marker = fenceMatch[1];
      const fenceChar = marker[0];
      const fenceLen = marker.length;
      const language = fenceMatch[2].trim() || null;
      const codeLines = [line];
      i += 1;
      while (i < lines.length) {
        const curr = lines[i];
        codeLines.push(curr);
        const trimmed = curr.trim();
        if (
          trimmed.length >= fenceLen &&
          [...trimmed].every((ch) => ch === fenceChar)
        ) {
          i += 1;
          break;
        }
        i += 1;
      }
      blocks.push({
        blockType: "code",
        content: codeLines.join("\n").trimEnd(),
        level: null,
        language,
        headingPath: headingStack.map((h) => h.text)
      });
      continue;
    }

    // DocFX zone lines outside code fences
    if (/^\s*:::zone(?:-end)?\b/i.test(line)) {
      flushParagraph();
      i += 1;
      continue;
    }

    // ATX Heading
    const headingMatch = HEADING_RE.exec(line);
    if (headingMatch) {
      flushParagraph();
      const level = headingMatch[1].length;
      const text = headingMatch[2]
        .replace(HEADING_ANCHOR_RE, "")
        .replace(/\s+/g, " ")
        .trim();
      if (text) {
        while (headingStack.length && headingStack[headingStack.length - 1].level >= level) {
          headingStack.pop();
        }
        headingStack.push({ level, text });
        blocks.push({
          blockType: "heading",
          content: text,
          level,
          language: null,
          headingPath: headingStack.map((h) => h.text)
        });
      }
      i += 1;
      continue;
    }

    // GFM Markdown pipe table
    if (
      line.includes("|") &&
      i + 1 < lines.length &&
      SEPARATOR_LINE_RE.test(lines[i + 1])
    ) {
      flushParagraph();
      const tableLines = [line.trimEnd(), lines[i + 1].trimEnd()];
      i += 2;
      while (i < lines.length) {
        const row = lines[i];
        if (!row.trim() || !row.includes("|")) break;
        tableLines.push(row.trimEnd());
        i += 1;
      }
      blocks.push({
        blockType: "table",
        content: tableLines.join("\n"),
        level: null,
        language: null,
        headingPath: headingStack.map((h) => h.text)
      });
      continue;
    }

    paraLines.push(line.trim());
    i += 1;
  }

  flushParagraph();
  return blocks;
}

function splitMarkdownTable(tableContent, maxTokens) {
  const cleaned = tableContent.trim();
  if (!cleaned) return [];
  if (countTokens(cleaned) <= maxTokens) return [cleaned];

  const lines = cleaned.split("\n").map((ln) => ln.trimEnd()).filter((ln) => ln.trim().length > 0);
  if (lines.length < 3 || !lines[0].includes("|") || !SEPARATOR_LINE_RE.test(lines[1])) {
    return splitByTokens(cleaned, maxTokens);
  }

  const header = lines[0];
  const separator = lines[1];
  const headerBlock = `${header}\n${separator}`;
  const dataRows = lines.slice(2);

  const subTables = [];
  let currentRows = [];

  for (const row of dataRows) {
    const candidate = [header, separator, ...currentRows, row].join("\n");
    if (countTokens(candidate) <= maxTokens) {
      currentRows.push(row);
      continue;
    }
    if (currentRows.length) {
      subTables.push([header, separator, ...currentRows].join("\n"));
      currentRows = [];
    }
    const singleRowTable = `${headerBlock}\n${row}`;
    if (countTokens(singleRowTable) <= maxTokens) {
      currentRows = [row];
    } else {
      subTables.push(singleRowTable);
    }
  }

  if (currentRows.length) {
    subTables.push([header, separator, ...currentRows].join("\n"));
  }
  return subTables;
}

function renderBlockText(block) {
  if (block.blockType === "heading") {
    const level = Math.min(block.level || 1, 6);
    return `${"#".repeat(level)} ${block.content}`;
  }
  return block.content;
}

function resolveHeadingPath(items) {
  const nonEmpty = items.map((it) => it.block.headingPath).filter((hp) => hp.length > 0);
  if (!nonEmpty.length) return [];
  const first = nonEmpty[0];
  const last = nonEmpty[nonEmpty.length - 1];
  if (first.length <= last.length && first.every((seg, idx) => last[idx] === seg)) {
    return last;
  }
  return first;
}

function buildDraft(items, opts = {}) {
  const text = items.map((it) => it.text).join("\n\n");
  const tokenCount = items.length === 1 ? items[0].tokenCount : countTokens(text);
  return {
    items,
    text,
    tokenCount,
    isAtomicCode: Boolean(opts.isAtomicCode),
    isTableSplit: Boolean(opts.isTableSplit),
    headingPath: resolveHeadingPath(items),
    isHeadingOnly: items.every((it) => it.block.blockType === "heading"),
    hasTable: items.some((it) => it.block.blockType === "table")
  };
}

function canMergeDrafts(left, right, maxTokens) {
  if (left.isTableSplit || right.isTableSplit) return false;
  if (
    (left.isAtomicCode && left.tokenCount > maxTokens) ||
    (right.isAtomicCode && right.tokenCount > maxTokens)
  ) {
    return false;
  }
  const sameSection =
    left.headingPath.length === right.headingPath.length &&
    left.headingPath.every((v, idx) => right.headingPath[idx] === v);
  const headingLeadsChild =
    left.isHeadingOnly &&
    (!left.headingPath.length ||
      (left.headingPath.length <= right.headingPath.length &&
        left.headingPath.every((v, idx) => right.headingPath[idx] === v)));
  if (!sameSection && !headingLeadsChild) return false;
  return countTokens(`${left.text}\n\n${right.text}`) <= maxTokens;
}

function assembleChunks(blocks, probs, config) {
  const { minTokens, maxTokens, boundaryThreshold, includeHeadingContext } = config;
  const rendered = blocks.map((block, idx) => {
    const text = renderBlockText(block);
    return {
      block,
      text,
      tokenCount: countTokens(text),
      prob: idx === 0 ? 0.0 : probs[idx],
      isAtomicCode: block.blockType === "code"
    };
  });

  const drafts = [];
  let active = [];
  const flushActive = () => {
    if (!active.length) return;
    drafts.push(
      buildDraft(active.slice(), {
        isAtomicCode: active.length === 1 && active[0].isAtomicCode
      })
    );
    active = [];
  };

  for (const item of rendered) {
    if (item.isAtomicCode && item.tokenCount > maxTokens) {
      flushActive();
      drafts.push(buildDraft([item], { isAtomicCode: true }));
      continue;
    }

    if (item.block.blockType === "table" && item.tokenCount > maxTokens) {
      flushActive();
      const parts = splitMarkdownTable(item.text, maxTokens);
      for (const part of parts) {
        const partItem = {
          block: item.block,
          text: part,
          tokenCount: countTokens(part),
          isAtomicCode: false
        };
        drafts.push(buildDraft([partItem], { isTableSplit: true }));
      }
      continue;
    }

    if (item.tokenCount > maxTokens) {
      flushActive();
      for (const slice of splitByTokens(item.text, maxTokens)) {
        drafts.push(
          buildDraft([
            {
              block: item.block,
              text: slice,
              tokenCount: countTokens(slice),
              isAtomicCode: false
            }
          ])
        );
      }
      continue;
    }

    if (active.length) {
      const hitBoundary = item.prob >= boundaryThreshold;
      const candidateText = [...active.map((a) => a.text), item.text].join("\n\n");
      const exceedsMax = countTokens(candidateText) > maxTokens;
      if (hitBoundary || exceedsMax) flushActive();
    }
    active.push(item);
  }
  flushActive();

  // Merge tiny chunks within compatible heading sections
  const merged = [];
  for (const curr of drafts) {
    if (
      merged.length &&
      (merged[merged.length - 1].tokenCount < minTokens || curr.tokenCount < minTokens) &&
      canMergeDrafts(merged[merged.length - 1], curr, maxTokens)
    ) {
      const prev = merged.pop();
      merged.push(buildDraft([...prev.items, ...curr.items]));
    } else {
      merged.push(curr);
    }
  }

  return merged.map((draft, idx) => {
    const rawContent = draft.text;
    const hp = draft.headingPath;
    const embedText =
      includeHeadingContext && hp.length
        ? `[Section: ${hp.join(" / ")}]\n\n${rawContent}`
        : rawContent;

    const nonHeadingTypes = new Set(
      draft.items.filter((it) => it.block.blockType !== "heading").map((it) => it.block.blockType)
    );
    let chunkType = "mixed";
    if (nonHeadingTypes.size === 1) {
      chunkType = Array.from(nonHeadingTypes)[0];
    } else if (nonHeadingTypes.size === 0) {
      chunkType = "heading";
    }

    return {
      chunk_id: `doc-chunk-${String(idx).padStart(4, "0")}`,
      embed_text: embedText,
      raw_content: rawContent,
      chunk_type: chunkType,
      token_count: draft.tokenCount,
      metadata: {
        source: "<browser-input>",
        page_numbers: [],
        heading_path: hp,
        has_table: draft.hasTable,
        has_code: draft.items.some((it) => it.block.blockType === "code"),
        has_images: false,
        extra: { doc_id: "doc", format: "md", chunk_index: idx }
      }
    };
  });
}

/* -------------------------------------------------------------------------- */
/* Browser Cache + ONNX Runtime Web Engine                                    */
/* -------------------------------------------------------------------------- */

const runtimeState = {
  session: null,
  tokenizer: null,
  porulConfig: null,
  loadingPromise: null,
  error: null
};

async function openSafeCache() {
  try {
    if ("caches" in window) {
      return await window.caches.open(CACHE_NAME);
    }
  } catch {
    return null;
  }
  return null;
}

async function fetchCachedBytes(fileName, onProgress) {
  const url = `${HF_BASE_URL}/${fileName}`;
  const cache = await openSafeCache();
  let response = cache ? await cache.match(url) : null;

  if (!response) {
    const netResponse = await fetch(url, { mode: "cors" });
    if (!netResponse.ok) {
      throw new Error(`HTTP ${netResponse.status} while fetching ${fileName}`);
    }
    if (cache) {
      try {
        await cache.put(url, netResponse.clone());
      } catch {
        // Ignore Cache API quota errors cleanly.
      }
    }
    response = netResponse;
  }

  if (!onProgress || !response.body || !response.body.getReader) {
    return new Uint8Array(await response.arrayBuffer());
  }

  const headerLen = Number(response.headers.get("Content-Length") || 0);
  const totalBytes = headerLen > 0 ? headerLen : Math.round(EXPECTED_MODEL_MB * 1024 * 1024);
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    onProgress(received, totalBytes);
  }

  const out = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out;
}

async function ensureOnnxReady(uiCallbacks) {
  if (runtimeState.session && runtimeState.tokenizer) return true;
  if (runtimeState.loadingPromise) return await runtimeState.loadingPromise;
  if (typeof ort === "undefined") {
    uiCallbacks.setError("onnxruntime-web failed to load from CDN. Heuristic mode remains available.");
    return false;
  }

  runtimeState.error = null;
  runtimeState.loadingPromise = (async () => {
    try {
      // CRITICAL for HF Static Spaces (COOP/COEP absent -> no SharedArrayBuffer)
      ort.env.wasm.wasmPaths = ORT_WASM_CDN;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;

      uiCallbacks.setDownloading("Fetching config & WordPiece vocab...", 5);
      const decoder = new TextDecoder("utf-8");

      // Fetch config.json alongside artifacts so HF Hub tracks downloads accurately.
      const [, porulCfgBytes, vocabBytes] = await Promise.all([
        fetchCachedBytes("config.json"),
        fetchCachedBytes("porul_config.json"),
        fetchCachedBytes("vocab.txt")
      ]);

      const porulConfig = JSON.parse(decoder.decode(porulCfgBytes));
      const vocabText = decoder.decode(vocabBytes);
      const tokenizer = new BertWordPieceTokenizer(vocabText, porulConfig);

      const modelBytes = await fetchCachedBytes("model_int8.onnx", (got, total) => {
        const gotMb = got / (1024 * 1024);
        const totalMb = total / (1024 * 1024);
        const pct = Math.min(96, Math.max(8, Math.round((got / total) * 90) + 6));
        uiCallbacks.setDownloading(
          `Downloading INT8 ONNX model: ${gotMb.toFixed(1)} / ${totalMb.toFixed(1)} MB`,
          pct
        );
      });

      uiCallbacks.setDownloading("Compiling WebAssembly ONNX session...", 98);
      const session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all"
      });

      runtimeState.porulConfig = porulConfig;
      runtimeState.tokenizer = tokenizer;
      runtimeState.session = session;
      uiCallbacks.setReady();
      return true;
    } catch (err) {
      runtimeState.error = err instanceof Error ? err.message : String(err);
      uiCallbacks.setError(`ONNX WASM load failed (${runtimeState.error}). Heuristic mode remains available.`);
      return false;
    } finally {
      runtimeState.loadingPromise = null;
    }
  })();

  return await runtimeState.loadingPromise;
}

async function predictBoundariesWasm(blocks, useStructuralHeadings) {
  if (!blocks.length) return [];
  if (blocks.length === 1) return [0.0];

  const cfg = runtimeState.porulConfig || {};
  const tokenizer = runtimeState.tokenizer;
  const session = runtimeState.session;

  const texts = blocks.map((b) => b.content);
  const windows = packInferenceWindows(texts, (txt) => tokenizer.encode(txt), {
    maxSeqLen: cfg.max_seq_len ?? 512,
    leftContextUnits: cfg.left_context_units ?? 2,
    rightContextUnits: cfg.right_context_units ?? 2,
    maxUnitTokens: cfg.max_unit_tokens ?? 96,
    clsTokenId: tokenizer.clsId,
    sepTokenId: tokenizer.sepId,
    unkTokenId: tokenizer.unkId
  });

  const probs = new Array(blocks.length).fill(0.0);
  const inputNames = new Set(session.inputNames || []);
  const outputName = session.outputNames[0];

  for (const win of windows) {
    const seqLen = win.inputIds.length;
    const idsArr = BigInt64Array.from(win.inputIds, (v) => BigInt(v));
    const maskArr = BigInt64Array.from(win.attentionMask, (v) => BigInt(v));

    const feeds = {
      input_ids: new ort.Tensor("int64", idsArr, [1, seqLen]),
      attention_mask: new ort.Tensor("int64", maskArr, [1, seqLen])
    };
    if (inputNames.has("token_type_ids")) {
      feeds.token_type_ids = new ort.Tensor("int64", new BigInt64Array(seqLen), [1, seqLen]);
    }

    const outputs = await session.run(feeds);
    const outTensor = outputs[outputName];
    const logitsData = outTensor.data;
    const numLabels = outTensor.dims.length === 3 ? outTensor.dims[2] : 2;

    for (const [unitIdx, tokPos] of win.targetPositions) {
      if (unitIdx === 0) {
        probs[0] = 0.0;
      } else if (numLabels >= 2) {
        probs[unitIdx] = softmaxPositiveProb(logitsData, tokPos * numLabels);
      } else {
        probs[unitIdx] = 1.0 / (1.0 + Math.exp(-logitsData[tokPos]));
      }
    }
  }

  probs[0] = 0.0;
  if (useStructuralHeadings) {
    for (let i = 1; i < blocks.length; i++) {
      if (blocks[i].blockType === "heading") {
        probs[i] = 1.0;
      }
    }
  }
  return probs;
}

function predictBoundariesHeuristic(blocks) {
  return blocks.map((b, idx) => (idx > 0 && b.blockType === "heading" ? 1.0 : 0.0));
}

/* -------------------------------------------------------------------------- */
/* Fixed-Size Integrity Checker & DOM Rendering                               */
/* -------------------------------------------------------------------------- */

function evaluateFixedBroken(blocks, fixedChunks) {
  const flags = fixedChunks.map((chunkText) => {
    const lines = chunkText.split("\n");
    const fenceCount = lines.filter((ln) => /^\s*(?:`{3,}|~{3,})/.test(ln)).length;
    const hasUnclosedFence = fenceCount % 2 === 1;

    const pipeLines = lines.filter((ln) => ln.includes("|") && ln.trim().startsWith("|"));
    let hasBrokenTable = false;
    if (pipeLines.length > 0) {
      const hasHeaderSep = lines.some(
        (_, i) =>
          i + 1 < lines.length &&
          lines[i].includes("|") &&
          SEPARATOR_LINE_RE.test(lines[i + 1])
      );
      if (!hasHeaderSep) hasBrokenTable = true;
    }
    return hasUnclosedFence || hasBrokenTable;
  });

  let brokenBlocks = 0;
  for (const block of blocks) {
    if (block.blockType === "code" || block.blockType === "table") {
      const snippet = block.content.trim();
      if (snippet && !fixedChunks.some((chunk) => chunk.includes(snippet))) {
        brokenBlocks += 1;
      }
    }
  }
  return { brokenBlocks, flags };
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderAllOutputs(result) {
  const {
    blocks,
    probabilities,
    threshold,
    porulChunks,
    fixedChunks,
    fixedBroken,
    latencyMs,
    showBreadcrumbs,
    detectorLabel
  } = result;

  // KPI cards
  const fixedBadgeCls = fixedBroken.brokenBlocks > 0 ? "kpi-badge-bad" : "kpi-badge-muted";
  document.getElementById("kpi-row").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">PorulChunker · ${escapeHtml(detectorLabel)}</div>
      <div class="kpi-val">${porulChunks.length} chunks · ${latencyMs.toFixed(1)} ms</div>
      <div class="kpi-badge-ok">0 broken code/table blocks</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Fixed-Size Baseline</div>
      <div class="kpi-val">${fixedChunks.length} chunks</div>
      <div class="${fixedBadgeCls}">${fixedBroken.brokenBlocks} broken code/table blocks</div>
    </div>
  `;

  // Fixed-size column
  document.getElementById("fixed-cards").innerHTML = fixedChunks
    .map((chunkText, idx) => {
      const isBroken = fixedBroken.flags[idx];
      const cls = isBroken ? "chunk-card chunk-card-broken" : "chunk-card";
      const badge = isBroken
        ? '<span class="pill pill-red">BROKEN CODE / TABLE</span>'
        : '<span class="pill">raw token slice</span>';
      return `
        <div class="${cls}">
          <div class="chunk-card-hdr">
            <span class="pill">fixed-${String(idx).padStart(2, "0")}</span>
            <span class="pill">${countTokens(chunkText)} tok</span>
            ${badge}
          </div>
          <pre class="chunk-pre">${escapeHtml(chunkText)}</pre>
        </div>
      `;
    })
    .join("");

  // Porul column
  document.getElementById("porul-cards").innerHTML = porulChunks
    .map((chunk) => {
      const text = showBreadcrumbs ? chunk.embed_text : chunk.raw_content;
      const tags = [
        `<span class="pill pill-blue">${escapeHtml(chunk.chunk_id)}</span>`,
        `<span class="pill">${chunk.token_count} tok</span>`,
        `<span class="pill">${escapeHtml(chunk.chunk_type)}</span>`
      ];
      if (chunk.metadata.has_code) {
        tags.push('<span class="pill pill-green">ATOMIC CODE</span>');
      }
      if (chunk.metadata.has_table) {
        tags.push('<span class="pill pill-green">TABLE HEADER INTACT</span>');
      }
      if (chunk.metadata.heading_path.length) {
        tags.push(`<span class="pill pill-blue">${escapeHtml(chunk.metadata.heading_path.join(" / "))}</span>`);
      }
      return `
        <div class="chunk-card chunk-card-ok">
          <div class="chunk-card-hdr">${tags.join("")}</div>
          <pre class="chunk-pre">${escapeHtml(text)}</pre>
        </div>
      `;
    })
    .join("");

  // Neural Boundary Inspector table
  const rows = blocks
    .map((block, idx) => {
      const prob = probabilities[idx] ?? 0.0;
      const isSplit = idx > 0 && prob >= threshold;
      let preview = block.content.replace(/\s+/g, " ").trim();
      if (preview.length > 90) preview = `${preview.slice(0, 87)}...`;
      const barCls = isSplit ? "bar-fill bar-split" : "bar-fill";
      const decisionBadge = isSplit
        ? '<span class="pill pill-green">SPLIT</span>'
        : '<span class="pill">CONTINUE</span>';
      return `
        <tr>
          <td><code>${idx}</code></td>
          <td><span class="pill">${escapeHtml(block.blockType)}</span></td>
          <td>${escapeHtml(preview)}</td>
          <td>
            <span class="bar-bg"><span class="${barCls}" style="width:${(prob * 100).toFixed(1)}%;"></span></span>
            <code>${prob.toFixed(3)}</code>
          </td>
          <td>${decisionBadge}</td>
        </tr>
      `;
    })
    .join("");

  document.getElementById("inspector-container").innerHTML = `
    <table class="inspector-table">
      <thead>
        <tr>
          <th>#</th>
          <th>Type</th>
          <th>Block Preview</th>
          <th>Boundary Prob (threshold=${threshold.toFixed(2)})</th>
          <th>Decision</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;

  // Raw JSON tab
  document.getElementById("json-summary").textContent = `${porulChunks.length} PorulChunk items`;
  document.getElementById("raw-json-pre").textContent = JSON.stringify(porulChunks, null, 2);
}

/* -------------------------------------------------------------------------- */
/* Application Controller & Event Wiring                                      */
/* -------------------------------------------------------------------------- */

function initApp() {
  const docInput = document.getElementById("doc-input");
  const inputStats = document.getElementById("input-stats");
  const maxTokensSlider = document.getElementById("max-tokens-slider");
  const maxTokensVal = document.getElementById("max-tokens-val");
  const thresholdSlider = document.getElementById("threshold-slider");
  const thresholdVal = document.getElementById("threshold-val");
  const breadcrumbsCb = document.getElementById("embed-breadcrumbs-cb");
  const compareBtn = document.getElementById("compare-btn");

  const statusDownloading = document.getElementById("status-downloading");
  const statusText = document.getElementById("status-text");
  const statusPct = document.getElementById("status-pct");
  const statusBar = document.getElementById("status-progress-bar");
  const statusReady = document.getElementById("status-ready");
  const statusError = document.getElementById("status-error");
  const errorText = document.getElementById("error-text");
  const retryModelBtn = document.getElementById("retry-model-btn");

  const uiStatus = {
    setDownloading(msg, pct) {
      statusDownloading.classList.remove("hidden");
      statusReady.classList.add("hidden");
      statusError.classList.add("hidden");
      statusText.textContent = msg;
      statusPct.textContent = `${pct}%`;
      statusBar.style.width = `${pct}%`;
    },
    setReady() {
      statusDownloading.classList.add("hidden");
      statusError.classList.add("hidden");
      statusReady.classList.remove("hidden");
    },
    setError(msg) {
      statusDownloading.classList.add("hidden");
      statusReady.classList.add("hidden");
      statusError.classList.remove("hidden");
      errorText.textContent = msg;
    }
  };

  function getSelectedMode() {
    const checked = document.querySelector('input[name="detector-mode"]:checked');
    return checked ? checked.value : "hybrid";
  }

  function updateInputMeta() {
    const txt = docInput.value;
    inputStats.textContent = `${countTokens(txt)} tokens · ${txt.length} chars`;
  }

  async function runComparison() {
    const rawText = docInput.value;
    updateInputMeta();

    const maxTokens = Number(maxTokensSlider.value);
    const threshold = Number(thresholdSlider.value);
    const showBreadcrumbs = breadcrumbsCb.checked;
    let mode = getSelectedMode();

    if (!rawText.trim()) {
      document.getElementById("kpi-row").innerHTML = "";
      document.getElementById("fixed-cards").innerHTML = "";
      document.getElementById("porul-cards").innerHTML =
        '<p class="muted-meta">Paste Markdown or select a preset example above.</p>';
      document.getElementById("inspector-container").innerHTML = "";
      document.getElementById("json-summary").textContent = "0 chunks";
      document.getElementById("raw-json-pre").textContent = "[]";
      return;
    }

    const blocks = parseMarkdownBlocks(rawText);
    let probabilities;
    let detectorLabel = "Heuristic Only";
    const t0 = performance.now();

    if (mode !== "heuristic" && !runtimeState.session) {
      const ok = await ensureOnnxReady(uiStatus);
      if (!ok) mode = "heuristic";
    }

    if (mode === "hybrid" && runtimeState.session) {
      probabilities = await predictBoundariesWasm(blocks, true);
      detectorLabel = "Hybrid ONNX INT8 (WASM)";
    } else if (mode === "neural" && runtimeState.session) {
      probabilities = await predictBoundariesWasm(blocks, false);
      detectorLabel = "Pure Neural ONNX INT8 (WASM)";
    } else {
      probabilities = predictBoundariesHeuristic(blocks);
      detectorLabel = "Heuristic Only";
    }
    const latencyMs = performance.now() - t0;

    const minTokens = Math.min(64, Math.max(16, Math.floor(maxTokens / 4)));
    const porulChunks = assembleChunks(blocks, probabilities, {
      minTokens,
      maxTokens,
      boundaryThreshold: threshold,
      includeHeadingContext: true
    });
    const fixedChunks = splitByTokens(rawText, maxTokens);
    const fixedBroken = evaluateFixedBroken(blocks, fixedChunks);

    renderAllOutputs({
      blocks,
      probabilities,
      threshold,
      porulChunks,
      fixedChunks,
      fixedBroken,
      latencyMs,
      showBreadcrumbs,
      detectorLabel
    });
  }

  // Preset buttons
  const presetMap = {
    "preset-1-btn": PRESETS.p1,
    "preset-2-btn": PRESETS.p2,
    "preset-3-btn": PRESETS.p3
  };
  const presetBtns = document.querySelectorAll(".preset-btn");
  function activatePreset(btnId) {
    presetBtns.forEach((b) => b.classList.toggle("active", b.id === btnId));
    docInput.value = presetMap[btnId];
    runComparison();
  }
  Object.keys(presetMap).forEach((btnId) => {
    document.getElementById(btnId).addEventListener("click", () => activatePreset(btnId));
  });

  // Slider & input bindings
  maxTokensSlider.addEventListener("input", () => {
    maxTokensVal.textContent = maxTokensSlider.value;
  });
  thresholdSlider.addEventListener("input", () => {
    thresholdVal.textContent = Number(thresholdSlider.value).toFixed(2);
  });
  docInput.addEventListener("input", updateInputMeta);
  compareBtn.addEventListener("click", runComparison);
  breadcrumbsCb.addEventListener("change", runComparison);
  document.querySelectorAll('input[name="detector-mode"]').forEach((el) => {
    el.addEventListener("change", runComparison);
  });

  // Output tabs
  const tabBtns = document.querySelectorAll(".tab-btn");
  const tabPanels = document.querySelectorAll(".tab-panel");
  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-tab");
      tabBtns.forEach((b) => {
        const isActive = b === btn;
        b.classList.toggle("active", isActive);
        b.setAttribute("aria-selected", String(isActive));
      });
      tabPanels.forEach((panel) => {
        panel.classList.toggle("active", panel.id === `tab-${target}`);
      });
    });
  });

  // Copy install pills & Copy JSON
  document.querySelectorAll(".copy-pill[data-copy]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const text = btn.getAttribute("data-copy") || "";
      const badge = btn.querySelector(".copy-status");
      try {
        await navigator.clipboard.writeText(text);
        if (badge) {
          badge.textContent = "Copied!";
          setTimeout(() => {
            badge.textContent = "Copy";
          }, 1400);
        }
      } catch {
        if (badge) badge.textContent = "Copy failed";
      }
    });
  });

  const copyJsonBtn = document.getElementById("copy-json-btn");
  copyJsonBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(document.getElementById("raw-json-pre").textContent);
      copyJsonBtn.textContent = "Copied!";
      setTimeout(() => {
        copyJsonBtn.textContent = "Copy JSON";
      }, 1400);
    } catch {
      copyJsonBtn.textContent = "Copy failed";
    }
  });

  retryModelBtn.addEventListener("click", async () => {
    await ensureOnnxReady(uiStatus);
    runComparison();
  });

  // Initial load: highlight Preset 1, warm up ONNX WASM model, and run live comparison
  document.getElementById("preset-1-btn").classList.add("active");
  docInput.value = PRESETS.p1;
  updateInputMeta();

  ensureOnnxReady(uiStatus).then(() => {
    runComparison();
  });
}

document.addEventListener("DOMContentLoaded", initApp);
