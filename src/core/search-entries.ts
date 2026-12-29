import { constants } from "node:buffer";
import type { Message, ToolCall } from "@earendil-works/pi-ai";
import type { RenderedEntry } from "./render-entries";
import { textOf, isContentBearing, extractToolCallText, extractToolCallArgsText, clip } from "./content";
import { extractPaths } from "./tool-args";
import { toolCallsOf } from "./nested-calls";
import { filteredText, frequencies, inspectText, matchesParts, type TextParts } from "./search-text";

export interface SearchHit extends RenderedEntry {
  /** Context snippet around the first matched term (only when query provided) */
  snippet?: string;
  /** Number of query terms matched (for ranking) */
  matchCount?: number;
}

/**
 * Result of a search, with enough metadata for a caller to report truncation
 * honestly (see `searchEntriesDetailed`). `searchEntries` stays `SearchHit[]`
 * for existing call sites that only need the hits themselves.
 */
export interface SearchResult {
  hits: SearchHit[];
  /** Genuine matches found before the hard cap was applied (after any
   *  relative-floor noise filtering). May exceed `hits.length`. */
  totalBeforeCap: number;
  /** True when the hard cap discarded matches (`totalBeforeCap > hits.length`). */
  truncated: boolean;
}
/** A file touched in one entry — used by mode:touched aggregation. */
export interface FileTouch {
  index: number;
  toolName: string;
  /** False when the call names the file but carries no file content to drill into (a multi-path script edit). */
  drillable?: false;
}

/** Aggregated view of a file touched across multiple entries. */
export interface TouchedFile {
  path: string;
  entries: FileTouch[];
}
const escapeRegex = (s: string): string =>
  s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** Quantifier starting at `i`, if any. Only unbounded forms (+, *, {n,}) can
 *  drive catastrophic backtracking. */
const quantifierAt = (p: string, i: number): { len: number; unbounded: boolean } => {
  const c = p[i];
  if (c === "+" || c === "*") return { len: 1, unbounded: true };
  if (c === "{") {
    const end = p.indexOf("}", i);
    const body = end === -1 ? "" : p.slice(i + 1, end);
    if (/^\d+(,\d*)?$/.test(body)) return { len: end - i + 1, unbounded: body.endsWith(",") };
  }
  return { len: 0, unbounded: false };
};

/**
 * Detect an unbounded quantifier applied to a group that already contains one,
 * e.g. `(a+)+` or `(\w*)*`. That shape makes the engine explore exponentially
 * many splits on a non-matching input. Alternation overlap like `(a|a)+` is not
 * covered here; the search budget in `searchEntries` is the backstop.
 */
const hasNestedQuantifier = (pattern: string): boolean => {
  const groups: boolean[] = []; // per open group: contains an unbounded quantifier
  let inClass = false;
  for (let i = 0; i < pattern.length; i++) {
    const c = pattern[i];
    if (c === "\\") { i++; continue; }
    if (inClass) { if (c === "]") inClass = false; continue; }
    if (c === "[") { inClass = true; continue; }
    if (c === "(") { groups.push(false); continue; }
    if (c === ")") {
      const inner = groups.pop() ?? false;
      const q = quantifierAt(pattern, i + 1);
      if (inner && q.unbounded) return true;
      if (groups.length) groups[groups.length - 1] ||= inner || q.unbounded;
      i += q.len;
      continue;
    }
    const q = quantifierAt(pattern, i);
    if (q.unbounded && groups.length) {
      groups[groups.length - 1] = true;
      i += q.len - 1;
    }
  }
  return false;
};

/** Try to compile as regex; fall back to escaped literal. Patterns with nested
 *  unbounded quantifiers are treated as literals rather than compiled. */
const safeRegex = (pattern: string): RegExp => {
  if (hasNestedQuantifier(pattern)) return new RegExp(escapeRegex(pattern), "i");
  try {
    return new RegExp(pattern, "i");
  } catch {
    return new RegExp(escapeRegex(pattern), "i");
  }
};

// Charge the backtracking guard to regex execution, not reading JSONL or
// counting words. Plain keywords cannot cause pathological backtracking.
const SEARCH_BUDGET_MS = 3000;

/** Detect if the query looks like a single regex pattern (contains regex metacharacters). */
const looksLikeRegex = (query: string): boolean =>
  /[|*+?{}()[\]\\^$.]/.test(query);

/** Build a regex for snippet highlighting — matches first available term. */
const snippetRegex = (terms: string[]): RegExp => {
  const alts = terms.map((t) => safeRegex(t).source);
  return new RegExp(alts.join("|"), "i");
};

// ── Stopwords for natural language queries ──
const STOPWORDS = new Set([
  // English
  "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
  "have", "has", "had", "do", "does", "did", "will", "would", "could",
  "should", "may", "might", "can", "shall", "of", "in", "to", "for",
  "with", "on", "at", "from", "by", "as", "into", "through", "during",
  "before", "after", "above", "below", "between", "out", "off", "over",
  "under", "again", "further", "then", "once", "here", "there", "when",
  "where", "why", "how", "all", "both", "each", "few", "more", "most",
  "other", "some", "such", "no", "nor", "not", "only", "own", "same",
  "so", "than", "too", "very", "just", "about", "it", "its", "that",
  "this", "what", "which", "who", "whom", "these", "those",
]);

// ── Query terms for text written without spaces ──

/** Han, kana (with the ー length mark) and Hangul: split into overlapping character pairs. */
const PAIRED_CHARS = "\\p{Script=Han}\\p{Script=Hiragana}\\p{Script=Katakana}\\u30FC\\p{Script=Hangul}";
/** Thai, Lao, Khmer, Myanmar: split into dictionary words. */
const WORD_CHARS = "\\p{Script=Thai}\\p{Script=Lao}\\p{Script=Khmer}\\p{Script=Myanmar}";
const NO_SPACE_RUN = new RegExp(`[${PAIRED_CHARS}]+|[${WORD_CHARS}]+`, "gu");
const HAS_NO_SPACE = new RegExp(`[${PAIRED_CHARS}${WORD_CHARS}]`, "u");
const WORD_RUN_START = new RegExp(`^[${WORD_CHARS}]`, "u");

const wordSegmenter = new Intl.Segmenter(undefined, { granularity: "word" });

/** Overlapping character pairs (規則数量 → 規則 則数 数量), counted in code points. */
const charPairs = (run: string): string[] => {
  const chars = Array.from(run);
  if (chars.length <= 2) return [run];
  return chars.slice(0, -1).map((c, i) => c + chars[i + 1]);
};

/** The pieces of one space-free token: its CJK runs as pairs, its Thai-like runs as words,
 *  and what sits between them (a Latin name inside a Chinese phrase) as is. */
const tokenPieces = (token: string): string[] => {
  const pieces: string[] = [];
  let last = 0;
  for (const m of token.matchAll(NO_SPACE_RUN)) {
    if (m.index > last) pieces.push(token.slice(last, m.index));
    const run = m[0];
    if (WORD_RUN_START.test(run)) {
      for (const seg of wordSegmenter.segment(run)) {
        if (/[\p{L}\p{N}]/u.test(seg.segment)) pieces.push(seg.segment);
      }
    } else {
      pieces.push(...charPairs(run));
    }
    last = m.index + run.length;
  }
  if (last < token.length) pieces.push(token.slice(last));
  return pieces;
};

/**
 * Query terms. Whitespace splits words in most languages, but Chinese, Japanese and Thai
 * write a whole phrase without spaces, so one query used to be one verbatim substring and
 * any change of wording found nothing. A token with such text keeps the whole token (an
 * exact phrase still scores highest) and adds its pieces, deduplicated, which BM25 ranks
 * and the multi-term floor trims. Character pairs for Han/kana/Hangul, as Lucene's CJK
 * bigrams do: Intl.Segmenter's dictionary splits technical words into single characters,
 * which match almost anything. Thai-like scripts have no such pairing and get the
 * segmenter's words. Tokens without such text are left exactly as before. (#75)
 */
const queryTerms = (query: string): string[] => {
  const terms: string[] = [];
  const seen = new Set<string>();
  for (const token of query.split(/\s+/)) {
    terms.push(token);
    seen.add(token);
    if (!HAS_NO_SPACE.test(token)) continue;
    for (const piece of tokenPieces(token)) {
      if (seen.has(piece)) continue;
      seen.add(piece);
      terms.push(piece);
    }
  }
  return terms;
};

/** Remove stopwords, keep meaningful terms. */
const filterStopwords = (terms: string[]): string[] => {
  const meaningful = terms.filter((t) => !STOPWORDS.has(t.toLowerCase()) && t.length > 1);
  // If all terms were stopwords, return original (don't lose everything)
  return meaningful.length > 0 ? meaningful : terms;
};

// ── BM25-lite scoring ──
const BM25_K = 1.2;
const BM25_B = 0.75;

interface TermCounts {
  dl: number;
  /** Term index and frequency pairs, in query order. */
  tf: number[];
}

/** The order of summation matters, including repeated query terms. */
function bm25Score(doc: TermCounts, idf: number[], avgDl: number): number {
  let score = 0;
  for (let i = 0; i < doc.tf.length; i += 2) {
    const tf = doc.tf[i + 1];
    const tfNorm = (tf * (BM25_K + 1)) / (tf + BM25_K * (1 - BM25_B + BM25_B * doc.dl / avgDl));
    score += idf[doc.tf[i]] * tfNorm;
  }
  return score;
}

/** Longest snippet line: a longer one is cut to a window around the match, or to its start. */
const SNIPPET_LINE_CHARS = 300;

const clipLine = (line: string, at: number): string => {
  if (line.length <= SNIPPET_LINE_CHARS) return line;
  const start = Math.max(0, Math.min(at - SNIPPET_LINE_CHARS / 2, line.length - SNIPPET_LINE_CHARS));
  const end = start + SNIPPET_LINE_CHARS;
  return `${start > 0 ? "…" : ""}${line.slice(start, end)}${end < line.length ? "…" : ""}`;
};

/** Keep two lines on either side and a bounded window of the current line.
 * For chunked matches the longest possible width bounds the overlap. */
function lineSnippet(chunks: Iterable<string>, regex: RegExp, width: number): string | undefined {
  const lines: string[] = [];
  let line = 0;
  let found = -1;
  let head = "";
  let tail = "";
  let hit = "";
  let at = 0;
  let omitted = false;
  const window = SNIPPET_LINE_CHARS + width;
  const lookahead = Math.max(SNIPPET_LINE_CHARS + 1, width);
  function append(piece: string) {
    if (head.length <= SNIPPET_LINE_CHARS) head += piece.slice(0, SNIPPET_LINE_CHARS + 1 - head.length);
    if (found < 0) {
      const text = tail + piece;
      const index = text.search(regex);
      if (index >= 0) {
        found = line;
        at = index;
        hit = text.slice(0, index + lookahead);
      } else if (text.length > window) {
        tail = text.slice(-window);
        omitted = true;
      } else tail = text;
    } else if (found === line && hit.length < at + lookahead) {
      const unfinished = hit.length < at + width;
      hit += piece.slice(0, at + lookahead - hit.length);
      // A longer term starting earlier may finish in this piece.
      if (unfinished) at = hit.search(regex);
    }
  }
  function finish() {
    if (found === line) {
      const clipped = clipLine(hit, at);
      lines.push(omitted && hit.length <= SNIPPET_LINE_CHARS ? "…" + clipped : clipped);
    } else if (found < 0 || line <= found + 2) {
      lines.push(clipLine(head, 0));
      if (found < 0 && lines.length > 2) lines.shift();
    }
    head = tail = "";
    omitted = false;
    line++;
  }
  for (const s of chunks) {
    let start = 0;
    for (let i = s.indexOf("\n"); i !== -1; i = s.indexOf("\n", start)) {
      if (found < 0 || line <= found + 2) append(s.slice(start, i));
      finish();
      start = i + 1;
    }
    if (found < 0 || line <= found + 2) append(s.slice(start));
  }
  finish();
  if (found < 0) return undefined;
  if (found > 2) lines.unshift(`...(${found - 2} lines above)`);
  if (line > found + 3) lines.push(`...(${line - found - 3} lines below)`);
  return lines.join("\n");
}

/**
 * Aggregate character budget for ALL toolCall arguments appended to one
 * message's searchable text — a single shared budget across every toolCall
 * in the message, not per call, so N toolCalls can't multiply the bound and
 * make one message's contribution to the BM25 doc corpus unbounded.
 *
 * Head-only cap: content past this budget is not indexed via toolCall
 * arguments at all. This is an honest tradeoff, not a proxy for full
 * coverage — a Write/Edit tool result commonly only acknowledges success
 * (e.g. "wrote 400 lines"), so a fact buried past the cap in a giant
 * argument is not guaranteed to be searchable elsewhere either.
 */
const TOOL_ARGS_BUDGET = 2000;

/**
 * Tool name of the recall tool itself (src/tools/recall.ts). A search
 * operation must not match its own query or its own prior output: the
 * vcc_recall invocation is persisted as an ordinary assistant toolCall (its
 * `{ query }` argument, excluded below in `toolCallArgsText`) followed by an
 * ordinary toolResult message (its `N matches for "<query>"` text, excluded
 * in `fullText`) — without both exclusions a repeated query keeps matching
 * its own prior invocation/output and the hit count grows on every search.
 * This is a targeted introspection invariant for one named tool, not a
 * general allowlist/blocklist over tool names or tool results.
 */
const RECALL_TOOL_NAME = "vcc_recall";

/** Text of every toolCall's arguments in a message's content, for search —
 *  bounded once, in aggregate, by TOOL_ARGS_BUDGET. Excludes the recall
 *  tool's own arguments (see RECALL_TOOL_NAME). */
const toolCallArgsText = (content: Message["content"], parts: TextParts): string => {
  if (!content || typeof content === "string") return "";
  const raw = (content as { type: string }[])
    .filter((part): part is ToolCall => part.type === "toolCall")
    .filter((part) => part.name?.toLowerCase() !== RECALL_TOOL_NAME)
    .map((part) => extractToolCallArgsText(part.arguments))
    .filter(Boolean)
    .join("\n");
  let prefix = "";
  for (const chunk of parts(raw)) {
    prefix += chunk.slice(0, TOOL_ARGS_BUDGET + 1 - prefix.length);
    if (prefix.length > TOOL_ARGS_BUDGET) break;
  }
  return clip(prefix, TOOL_ARGS_BUDGET);
};

/**
 * Build full searchable text for a message: text parts plus toolCall
 * arguments (bash command, Write/Edit content, etc.) so a match that only
 * exists in a tool call's arguments is still findable and its snippet is
 * derived from the same text.
 *
 * The recall tool's own toolResult is excluded (searchable text ""): it
 * echoes back `N matches for "<query>"` from the *previous* recall call, so
 * indexing it would make a repeated query self-match and grow with every
 * search. This only affects search indexing — browse/no-query returns
 * entries before fullText runs (see `searchEntries`), and #N expand reads
 * the message/entry directly, not through this function, so the toolResult
 * is still fully visible there.
 */
const fullText = (msg: Message, parts: TextParts): string => {
  if ((msg as any).role === "bashExecution") {
    return `${(msg as any).command ?? ""} ${(msg as any).output ?? ""}`;
  }
  if (msg.role === "toolResult" && msg.toolName?.toLowerCase() === RECALL_TOOL_NAME) {
    return "";
  }
  const text = textOf(msg.content);
  const argsText = toolCallArgsText(msg.content, parts);
  return argsText ? `${text}\n${argsText}` : text;
};

/**
 * Compute file indicators from a message, counting non-empty content lines
 * per content-bearing file call. Shape-based — no tool-name allowlist.
 *
 * Ported from pi-blackhole (https://github.com/k0valik/pi-blackhole, MIT) by
 * k0valik — a pi-vcc derivative.
 */
export function getFileIndicators(msg: Message): { toolName: string; path: string; lineCount: number; drillable: boolean }[] {
  const indicators: { toolName: string; path: string; lineCount: number; drillable: boolean }[] = [];
  // A file written from a script is recorded on the script's result entry.
  for (const part of toolCallsOf(msg)) {
    const args = part.arguments;
    const drillable = isContentBearing(args);
    // A multi-path edit tool: a script (`code`) edits the listed `paths`, so there is no per-file content.
    if (!drillable && !(typeof args.code === "string" && Array.isArray(args.paths))) continue;
    const totalText = extractToolCallText(args);
    const nonEmpty = totalText.split("\n").filter((l) => l.trim().length > 0);
    for (const path of extractPaths(args)) {
      indicators.push({
        toolName: part.name || "",
        path,
        lineCount: nonEmpty.length,
        drillable,
      });
    }
  }
  return indicators;
}

/**
 * Aggregate file operations across all entries for mode:touched.
 *
 * Ported from pi-blackhole (https://github.com/k0valik/pi-blackhole, MIT) by
 * k0valik — a pi-vcc derivative.
 */
export function addTouches(map: Map<string, TouchedFile>, msg: Message, index: number) {
  for (const call of toolCallsOf(msg)) {
    const args = call.arguments;
    const drillable = isContentBearing(args);
    if (!drillable && !(typeof args.code === "string" && Array.isArray(args.paths))) continue;
    for (const path of extractPaths(args)) {
      let file = map.get(path);
      if (!file) {
        file = { path, entries: [] };
        map.set(path, file);
      }
      file.entries.push({ index, toolName: call.name, ...(!drillable && { drillable: false as const }) });
    }
  }
}

export function getTouchedFiles(messages: Message[], rendered: RenderedEntry[]): TouchedFile[] {
  const map = new Map<string, TouchedFile>();
  messages.forEach((msg, i) => addTouches(map, msg, rendered[i]?.index ?? i));
  return Array.from(map.values());
}

/**
 * Relative BM25 noise floor for MULTI-TERM natural-language queries only:
 * after sorting by score, drop hits scoring below this fraction of the top
 * score. Relative (not absolute) because BM25 magnitudes vary with corpus
 * size and document length, so a fixed score threshold would behave
 * inconsistently across short vs. long sessions.
 *
 * Applied only when the query has >=2 DISTINCT effective terms after
 * stopword filtering and case/duplicate normalization (see the
 * `effectiveTermCount >= 2` gate below `searchEntriesDetailed` uses before
 * calling `applyRelativeFloor`). Distinct, not raw count: "auth auth" or
 * "Auth AUTH" is semantically a single-term query and must bypass the floor
 * like any other single term — repeating or casing a word doesn't turn it
 * into the multi-term OR-tail noise this floor targets. The normalization is
 * gate-only; it doesn't change `terms` or the BM25 scoring itself, which
 * already matches case-insensitively. For a genuine single term, every hit's
 * occurrence already satisfies the whole query — its BM25 score differences
 * reflect term frequency and document length, not multi-term OR-tail noise,
 * so filtering by it there risks real matches for no corresponding noise
 * reduction. Evidence below confirmed this rather than assuming it.
 *
 * Evidence (scripts/benchmark-recall-quality.ts, run through this exact
 * production function via its `tuning` override — not a duplicate scoring
 * implementation). Two independent runs against real session corpora (23
 * sessions/161 queries and 31 sessions/222 queries; exact counts vary with
 * whatever real sessions are available locally, so both are reported rather
 * than treating one as a fixed target):
 *   - floor=0.20 on multi-term queries: median result count 49→23 (run 1,
 *     n=69) and 60.5→23.5 (run 2, n=98); p90 142.8→81 and 126.2→75.3.
 *     Zero-hit count stayed 0 in both runs, top-1 never changed (0/69,
 *     0/98). Top-5 membership shifted in 5/69 (7%) and 5/98 (5%).
 *   - floor=0.10 was too weak to "meaningfully" remove the tail (multi-term
 *     median only 49→39 / 60.5→42); floor=0.25 removed more but roughly
 *     doubled the multi-term top-5 disruption (8/69, run 1) for little extra
 *     median gain over 0.20. 0.20 is the least aggressive setting that
 *     meaningfully thinned the tail.
 *   - Single-term queries with the floor gated off: every floor candidate
 *     (0, 0.10, 0.20, 0.25) produced byte-identical results — 0/92 and
 *     0/124 top-5 changes in both runs, confirming the gate is a true no-op
 *     rather than an untested assumption. Before this gate existed, applying
 *     0.20 unconditionally still changed single-term top-5 in a small but
 *     non-zero fraction of queries (1/140 in this repo's own rerun, 1/124 in
 *     an independent reviewer rerun) for negligible median movement — real
 *     false-negative risk for no real noise benefit, which is why the gate
 *     exists.
 *
 * The top-scoring hit always survives by construction, independent of the
 * evidence above: its own score always satisfies `score >= topScore * floor`
 * for any floor <= 1, so a non-empty scored[] can never be filtered to zero.
 */
const BM25_RELATIVE_FLOOR = 0.2;

/**
 * Hard cap on total SEARCH results, applied to both the natural-language
 * (post-floor) and regex result paths so pagination stays bounded regardless
 * of how noisy or broad a query is.
 *
 * Evidence (same bench/corpora as BM25_RELATIVE_FLOOR, floor disabled to
 * isolate the cap's effect; run 1 = 161 queries, run 2 = 222 queries):
 * uncapped result counts ranged up to 380 (median 32 / 29.5, p90 119 /
 * 115.9). cap=50 sits ABOVE the corpus's own median in both runs but BELOW
 * its p90 — it leaves the typical (median) query unclipped while still
 * bounding the long tail: only 46/161 (29%) and 66/222 (30%) of queries were
 * truncated by it, versus 90/161 (56%) and 124/222 (56%) for cap=25, which
 * would also clip plenty of unremarkable ~30-match queries well under what
 * "noisy" implies. cap=50 also bounds the worst case (380) down by 87%.
 * Combined with the floor (production policy: floor=0.20 multi-term-only,
 * cap=50, vs. no filtering at all): 0 zero-hit regressions and 0 top-1
 * changes in both runs; top-5 changed in 5/161 (3%) and 5/222 (2%); median
 * result count 32→18 and 29.5→20; p90 119→50 and 115.9→50.
 */
const SEARCH_RESULT_CAP = 50;

/**
 * Tuning overrides for `searchEntriesDetailed`. Exists only so the offline
 * bench (scripts/benchmark-recall-quality.ts) and targeted tests can
 * exercise the real scoring/capping pipeline against candidate constants —
 * production call sites (`searchEntries`, the recall tool) never pass this
 * and always get `BM25_RELATIVE_FLOOR`/`SEARCH_RESULT_CAP`.
 */
export interface SearchTuning {
  relativeFloor?: number;
  cap?: number;
}

type SearchFields = Pick<RenderedEntry, "role" | "files" | "attached" | "summary">;

interface Candidate<T> {
  ref: T;
  inStats: boolean;
  /** Undefined until tested, null when the subject exceeds the engine limit. */
  regexHit?: boolean | null;
  encoded?: number[];
  counts?: TermCounts;
}

function* wrap(prefix: string, body: Iterable<string>, suffix: string) {
  yield prefix;
  yield* body;
  yield suffix;
}

/** JS regexes (including backreferences and lookarounds) require one exact
 * string. Never give the engine independent chunks and miss cross-chunk hits. */
function regexInput(chunks: Iterable<string>, replay: () => Iterable<string>): string | null {
  if (Array.isArray(chunks) && chunks.length === 1) return chunks[0];
  // RegExp.input can retain the previous subject while V8 flattens the next.
  // Size one external buffer instead of accumulating JS strings and joining.
  let length = 0;
  let wide = false;
  for (const chunk of chunks) {
    length += chunk.length;
    if (length > constants.MAX_STRING_LENGTH) return null;
    wide ||= /[^\x00-\xff]/.test(chunk);
  }
  const encoding = wide ? "utf16le" : "latin1";
  const buffer = Buffer.allocUnsafe(length * (wide ? 2 : 1));
  let offset = 0;
  for (const chunk of replay()) offset += buffer.write(chunk, offset, encoding);
  if (offset !== buffer.length) throw new Error("Session changed during regex search");
  return buffer.toString(encoding);
}

export function createSearch<T>(
  query: string,
  load: (ref: T, display?: boolean) => { entry: RenderedEntry; msg?: Message },
  parts: TextParts = (s) => [s],
  tuning?: SearchTuning,
) {
  const raw = query.trim();
  const regex = looksLikeRegex(raw) ? safeRegex(raw) : undefined;
  const terms = filterStopwords(queryTerms(raw));
  const global = terms.map((term) => new RegExp(safeRegex(term).source, "gi"));
  // Without anchors, escapes, groups or repetition, the pattern length is
  // an upper bound. This includes file names with dots and prose ending in '?'.
  const whole = regex && /[\\^$()*+{}]/.test(raw);
  const widths = terms.map((term) => whole ? 0 : term.length);
  const multi = new Set(terms.map((t) => t.toLowerCase())).size >= 2;
  const cap = tuning?.cap ?? SEARCH_RESULT_CAP;
  const floor = tuning?.relativeFloor ?? BM25_RELATIVE_FLOOR;
  const rows: Candidate<T>[] = [];
  let regexMs = 0;
  let incomplete = false;
  function collect(row: Candidate<T>, entry: SearchFields, msg: Message | undefined, pattern: boolean) {
    row.inStats = !entry.attached;
    const text = msg ? fullText(msg, parts) : entry.summary;
    const prefix = entry.role + " ";
    const suffix = " " + (entry.files?.join(" ") ?? "");
    const { length, encoded } = inspectText(prefix, text, suffix, parts);
    if (encoded.length) row.encoded = encoded;
    const body = encoded.length ? filteredText(text, parts, encoded) : parts(text);
    const hay = Array.isArray(body) && body.length === 1 ? [prefix + text + suffix] : wrap(prefix, body, suffix);
    const input = whole ? regexInput(hay, () => wrap(prefix, filteredText(text, parts, encoded), suffix)) : undefined;
    if (input === null) {
      // Don't lose matches in other entries, or silently claim a complete search.
      row.regexHit = null;
      incomplete = true;
      return;
    }
    const start = regex ? performance.now() : 0;
    if (pattern && regex) {
      row.regexHit = input === undefined ? matchesParts(hay, regex, raw.length) : regex.test(input);
    } else {
      const counts = frequencies(input === undefined ? hay : [input], global, widths, !!regex);
      const tf = [];
      for (let i = 0; i < counts.length; i++) if (counts[i]) tf.push(i, counts[i]);
      row.counts = { dl: length, tf };
    }
    if (regex) {
      regexMs += performance.now() - start;
      if (regexMs > SEARCH_BUDGET_MS) {
        throw new Error(`Search aborted: query exceeded ${SEARCH_BUDGET_MS}ms. Use fewer or more specific words; ` +
          "for a regex, avoid nested quantifiers such as (a+)+.");
      }
    }
  }

  function add(ref: T, entry?: SearchFields, msg?: Message) {
    const row = { ref, inStats: true };
    if (entry) collect(row, entry, msg, true);
    rows.push(row);
  }

  function rank(include: (ref: T) => boolean = () => true) {
    const selected = rows.filter((row) => include(row.ref));
    const matches: Candidate<T>[] = [];
    if (regex) {
      for (const row of selected) {
        if (row.regexHit === undefined) {
          const { entry, msg } = load(row.ref);
          collect(row, entry, msg, true);
        }
        if (row.regexHit) matches.push(row);
      }
    }
    const pattern = matches.length > 0;
    if (!pattern) {
      const df = new Map<string, number>();
      let n = 0, total = 0;
      for (const row of selected) {
        if (row.regexHit === null) continue;
        if (!row.counts) {
          const { entry, msg } = load(row.ref);
          collect(row, entry, msg, false);
        }
        const doc = row.counts!;
        if (doc.tf.length) matches.push(row);
        if (!row.inStats) continue;
        n++;
        total += doc.dl;
        for (let i = 0; i < doc.tf.length; i += 2) {
          const term = terms[doc.tf[i]];
          df.set(term, (df.get(term) ?? 0) + 1);
        }
      }
      const avgDl = total / Math.max(n, 1);
      const idf = terms.map((term) => {
        const freq = df.get(term) ?? 0;
        return Math.log((n - freq + 0.5) / (freq + 0.5) + 1);
      });
      const scored = matches.map((row) => ({ row, score: bm25Score(row.counts!, idf, avgDl) }));
      scored.sort((a, b) => b.score - a.score);
      const top = scored[0]?.score;
      matches.length = 0;
      for (const { row, score } of scored) {
        if (!multi || top <= 0 || score >= top * floor) matches.push(row);
      }
    }
    const totalBeforeCap = matches.length;
    const hits = matches.slice(0, cap);
    const snip = pattern ? regex! : snippetRegex(terms);
    function display(row: Candidate<T>): SearchHit {
      const { entry, msg } = load(row.ref, true);
      const text = msg ? fullText(msg, parts) : entry.summary;
      const body = row.encoded ? filteredText(text, parts, row.encoded) : parts(text);
      const input = whole ? regexInput(body, () => filteredText(text, parts, row.encoded ?? [])) : undefined;
      if (input === null) throw new Error("Session changed during regex search");
      const snippet = lineSnippet(input === undefined ? body : [input], snip, pattern ? raw.length : Math.max(...widths));
      return { ...entry, snippet, matchCount: pattern ? 1 : row.counts!.tf.length / 2 };
    }
    return { hits, totalBeforeCap, truncated: hits.length < totalBeforeCap, display };
  }
  return { add, rank, isPattern: !!regex, get incomplete() { return incomplete; } };
}

export const searchEntriesDetailed = (
  entries: RenderedEntry[],
  messages: Message[],
  query?: string,
  tuning?: SearchTuning,
): SearchResult => {
  if (!query?.trim()) return { hits: entries, totalBeforeCap: entries.length, truncated: false };
  const search = createSearch<number>(query, (i) => ({ entry: entries[i], msg: messages[i] }), undefined, tuning);
  for (let i = 0; i < entries.length; i++) search.add(i, entries[i], messages[i]);
  const { hits, totalBeforeCap, truncated, display } = search.rank();
  return { hits: hits.map(display), totalBeforeCap, truncated };
};

export const searchEntries = (
  entries: RenderedEntry[],
  messages: Message[],
  query?: string,
): SearchHit[] => searchEntriesDetailed(entries, messages, query).hits;
