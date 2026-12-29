import { readMessage, render, scanMessages, type MessageRef } from "./load-messages";
import { withSessionFile, type SessionFile } from "./jsonl";
import { searchFields } from "./render-entries";
import { createSearch, addTouches, type TouchedFile } from "./search-entries";
import { formatRecallEntry, formatRecallOutput, formatTouchedOutput, TOUCHED_PAGE_SIZE } from "./format-recall";
import { activeLineage, type LineageEntryLike, type LineageSessionManagerLike } from "./lineage";
import { expandEntryFile } from "./drill-down";
import type { RecallScope } from "./recall-scope";
import type { RecallRequest } from "./recall-request";
import type { Message } from "@earendil-works/pi-ai";

export const SEARCH_PAGE_SIZE = 5;
export const RANGE_PAGE_SIZE = 20;
export const RECENT_COUNT = 25;

export interface RecallView {
  sessionFile: string;
  scope: RecallScope;
  sessionManager: LineageSessionManagerLike;
  skipCustomTypes: readonly string[];
}

export const openRecallView = (
  sessionFile: string,
  scope: RecallScope,
  sessionManager: LineageSessionManagerLike,
  skipCustomTypes: readonly string[] = [],
): RecallView => ({ sessionFile, scope, sessionManager, skipCustomTypes });

function canExcludeTurn(branch: LineageEntryLike[] | undefined): boolean {
  if (!branch) return false;
  for (let i = branch.length - 1; i >= 0; i--) {
    const e = branch[i];
    if (e?.type === "compaction") return false;
    if (e?.type === "message" && e.message?.role === "user") break;
  }
  return true;
}

/**
 * When the current conversation path has nothing for a query, range or
 * #N:path, recall answers from edited or retried branches instead and says so
 * on the first line. An explicit scope:'all' never needs this.
 */
const OFF_PATH_NOTE =
  "Nothing on the current conversation path; showing edited or retried branches (scope:'all').\n\n";

export const invalidExpandIndices = (requested: number[], available: Set<number>): number[] =>
  requested.filter((i) => !Number.isInteger(i) || !available.has(i));

/** Surface-specific wording: the tool says page:N, the command says /pi-vcc-recall … page:N. */
export interface RecallPagingHints {
  outOfRange(query: string, scope: RecallScope, totalPages: number, truncated: boolean): string;
  nextPage(query: string, scope: RecallScope, page: number): string;
  /** Next step after a search page, pointing at its first hit. The command has none. */
  aroundHit?(index: number, scope: RecallScope): string;
  /**
   * Leave the current turn (last user message on the path and everything after
   * it) out of search: the agent has it in context, and its question would
   * otherwise match itself. Only the tool sets this; a /pi-vcc-recall command
   * adds no user message, so the last one there belongs to a finished turn.
   */
  skipCurrentTurn?: boolean;
}

const IGNORED_REASON: Record<RecallRequest["action"]["kind"], string> = {
  drill: "a #N:path query runs alone",
  touched: "mode:'touched' runs alone",
  expand: "expand runs alone; send the rest in a separate call",
  range: "range runs alone; send the rest in a separate call",
  search: "",
  recent: "page applies to query or range results",
};

/** One line naming params the action did not use, so nothing is dropped silently. */
export const ignoredNote = (request: RecallRequest): string =>
  (request.dropped?.length ? `Ignored: ${request.dropped.join(", ")}.\n\n` : "") +
  (request.ignored?.length
    ? `Ignored: ${request.ignored.join(", ")} (${IGNORED_REASON[request.action.kind]}).\n\n`
    : "");

/** Ceiling for one recall result in UTF-8 bytes, as Pi's read tool counts its
 *  50 KB: one long entry (a base64 image on one line) must not flood the context. */
export const RECALL_OUTPUT_BYTES = 50 * 1024;

type Output = string | Iterable<string>;

function* withNote(note: string, output: Output) {
  yield note;
  if (typeof output === "string") yield output;
  else yield* output;
}

function capOutput(file: SessionFile, output: Iterable<string>): string {
  let bytes = 0;
  let text = "";
  for (const part of output) {
    for (const chunk of file.parts(part)) {
      bytes += Buffer.byteLength(chunk, "utf8");
      if (text.length <= RECALL_OUTPUT_BYTES) text += chunk.slice(0, RECALL_OUTPUT_BYTES + 1 - text.length);
    }
  }
  if (bytes <= RECALL_OUTPUT_BYTES) return text;
  const { read, written } = new TextEncoder().encodeInto(text, new Uint8Array(RECALL_OUTPUT_BYTES));
  return `Warning: output clipped at ${written} of ${bytes} bytes (one recall result is capped at 50 KB). ` +
    `Ask for less at once: fewer expand indices, a narrower query, or a line range for file content ('#N:path:offset:limit').\n\n` +
    `${text.slice(0, read)}\n...[clipped at 50 KB]`;
}

export const runRecall = (request: RecallRequest, view: RecallView, hints: RecallPagingHints): string =>
  withSessionFile(view.sessionFile, (file) =>
    capOutput(file, withNote(ignoredNote(request), runAction(request, view, hints, file))));

type Scan = (visit: (ref: MessageRef, msg: Message) => void) => void;

function runAction(request: RecallRequest, view: RecallView, hints: RecallPagingHints, file: SessionFile): Output {
  const { action } = request;
  const scopeAll = view.scope === "all";
  const skipTurn = action.kind === "search" && hints.skipCurrentTurn;
  const lineage = !scopeAll || skipTurn ? activeLineage(view.sessionManager) : undefined;
  const excludeTurn = skipTurn && canExcludeTurn(lineage?.branch);
  const scan: Scan = (visit) => scanMessages(file, lineage?.ids, view.skipCustomTypes, visit);

  switch (action.kind) {
    case "drill": {
      const t = action.target;
      let target: Message | undefined;
      let onPath = false;
      scan((ref, msg) => {
        if (ref.index !== t.index) return;
        if (ref.onPath) onPath = true;
        if (!ref.attached) target = msg;
      });
      return withNote(onPath || scopeAll ? "" : OFF_PATH_NOTE,
        expandEntryFile(target, file.parts, t.index, t.pathPattern, t.full, t.offset, t.limit));
    }
    case "touched": {
      const files = new Map<string, TouchedFile>();
      scan((ref, msg) => { if (ref.onPath) addTouches(files, msg, ref.index); });
      return runTouched(action.page, Array.from(files.values()));
    }
    case "expand":
      return runExpand(action.indices, file, scan, scopeAll);
    case "range":
      return runRange(action.range, action.page, file, scan, scopeAll);
    case "search":
      return runSearch(action.query, action.page, file, scan, view.scope, hints, !!excludeTurn);
    case "recent": {
      const recent: MessageRef[] = [];
      scan((ref) => {
        if (!ref.onPath) return;
        if (recent.length === RECENT_COUNT) recent.shift();
        recent.push(ref);
      });
      const shown = recent.map((ref) => render(ref, readMessage(file, ref)));
      return (scopeAll ? "Scope: all\n\n" : "") + formatRecallOutput(shown, action.query);
    }
  }
}

/** Tool output shown with an expanded call, clipped so one expand cannot flood the context. */
export const PAIRED_RESULT_CHARS = 4000;

const toolCallIds = (msg: Message | undefined): string[] =>
  msg?.role === "assistant" && Array.isArray(msg.content)
    ? msg.content.flatMap((b: any) => (b?.type === "toolCall" && typeof b.id === "string" ? [b.id] : []))
    : [];

/**
 * Full text of the requested entries. An expanded tool call brings its tool
 * results along (matched by toolCallId, clipped to PAIRED_RESULT_CHARS), so
 * the agent does not have to know the result sits at a later #N. An entry also
 * brings the extension messages shown under its #N, in reading order: they
 * have no #N of their own, so this is the only way to read one in full.
 * Entries off the current path are served from the whole session and named in
 * a note.
 */
function* runExpand(indices: number[], file: SessionFile, scan: Scan, scopeAll: boolean) {
  const requested = new Set(indices);
  const byIndex = new Map<number, MessageRef>();
  const attached = new Map<number, MessageRef[]>();
  const paired = new Map<number, MessageRef[]>();
  interface PendingCall { index: number; ids: Set<string> }
  let path: PendingCall | undefined;
  let wide: PendingCall | undefined;
  function append(map: Map<number, MessageRef[]>, index: number, ref: MessageRef) {
    const list = map.get(index);
    if (list) list.push(ref);
    else map.set(index, [ref]);
  }
  scan((ref, msg) => {
    if (ref.attached) {
      if (requested.has(ref.index)) append(attached, ref.index, ref);
      return;
    }
    if (requested.has(ref.index)) byIndex.set(ref.index, ref);
    if (ref.role === "assistant") {
      const call = requested.has(ref.index) ? { index: ref.index, ids: new Set(toolCallIds(msg)) } : undefined;
      if (ref.onPath) path = call;
      wide = ref.onPath ? undefined : call;
    } else if (ref.role === "toolResult" && ref.toolCallId !== undefined) {
      for (const call of [wide, ref.onPath ? path : undefined]) {
        if (call?.ids.delete(ref.toolCallId) && !requested.has(ref.index)) append(paired, call.index, ref);
      }
    }
  });
  const invalid = indices.filter((i) => !byIndex.has(i));
  if (invalid.length) {
    yield `Cannot expand indices outside session history: ${invalid.join(", ")}`;
    return;
  }
  const offPath = indices.filter((i) => !byIndex.get(i)?.onPath).map((i) => `#${i}`);
  if (scopeAll) yield "Scope: all\n\n";
  if (offPath.length) yield `${offPath.join(", ")} ${offPath.length === 1 ? "is" : "are"} not on the current conversation path (edited or retried branch).\n\n`;
  if (!indices.length) { yield formatRecallOutput([]); return; }
  yield `Expanded ${indices.map((i) => `#${i}`).join(", ")}:`;
  function show(ref: MessageRef, call?: number): string {
    const entry = render(ref, readMessage(file, ref), true);
    if (call !== undefined) {
      let length = 0;
      let preview = "";
      for (const chunk of file.parts(entry.summary)) {
        length += chunk.length;
        if (preview.length < PAIRED_RESULT_CHARS) preview += chunk.slice(0, PAIRED_RESULT_CHARS - preview.length);
      }
      if (length > PAIRED_RESULT_CHARS) {
        entry.summary = `${preview}\n...[result of #${call} clipped at ${PAIRED_RESULT_CHARS} of ${length} chars; expand:[${ref.index}] for all of it]`;
      }
    }
    return "\n\n" + formatRecallEntry(entry);
  }
  for (const index of indices) {
    const ref = byIndex.get(index)!;
    const under = (attached.get(index) ?? []).filter((other) => !ref.onPath || other.onPath);
    for (const ext of under) if (ext.at.offset < ref.at.offset) yield show(ext);
    yield show(ref);
    for (const result of paired.get(index) ?? []) yield show(result, index);
    for (const ext of under) if (ext.at.offset > ref.at.offset) yield show(ext);
  }
}

/**
 * Entries #from..#to in order, RANGE_PAGE_SIZE per page, same per-entry clip
 * as search and recent. Indices are the global #N space shared with summaries
 * (global-indices.ts), so a ref copied from a summary lands on its message.
 */
function runRange(range: unknown[], page: number, file: SessionFile, scan: Scan, all: boolean): string {
  const [from, to] = range;
  if (range.length !== 2 || !Number.isInteger(from) || !Number.isInteger(to) || (from as number) < 0 || (from as number) > (to as number)) {
    return `Invalid range ${JSON.stringify(range)}: use range:[from, to] with two #N indices, from <= to.`;
  }
  const lo = from as number;
  let hi = to as number;
  const start = (page - 1) * RANGE_PAGE_SIZE;
  const path = { count: 0, last: -1, page: [] as MessageRef[] };
  const wide = { count: 0, last: -1, page: [] as MessageRef[] };
  function consider(pool: typeof path, ref: MessageRef) {
    pool.last = ref.index;
    if (ref.index < lo || ref.index > hi) return;
    if (pool.count++ >= start && pool.page.length < RANGE_PAGE_SIZE) pool.page.push(ref);
  }
  scan((ref) => {
    if (ref.onPath) consider(path, ref);
    if (!all && !path.count) consider(wide, ref);
  });
  const fallback = !path.count && wide.count > 0;
  const scopeAll = all || fallback;
  const { count, last: lastIndex, page: entries } = fallback ? wide : path;
  if (!count) {
    return `No messages #${lo}..#${hi} in session history${lastIndex >= 0 ? ` (last entry is #${lastIndex})` : ""}.`;
  }
  const note = fallback ? OFF_PATH_NOTE : "";
  const clamped = hi > lastIndex;
  if (clamped) hi = lastIndex;

  const totalPages = Math.ceil(count / RANGE_PAGE_SIZE);
  const counts = `${count} messages${scopeAll ? ", scope: all" : ""}${clamped ? `, #${hi} is the last entry` : ""}`;
  if (page > totalPages) {
    return note + `Page ${page} is outside the available range 1-${totalPages} (#${lo}..#${hi}: ${counts}). Use a page between 1 and ${totalPages}.`;
  }
  const header = totalPages > 1
    ? `Range #${lo}..#${hi}, page ${page}/${totalPages} (${counts})`
    : `Range #${lo}..#${hi} (${counts})`;
  const footer = page < totalPages
    ? `\n--- Use range:[${lo}, ${hi}] page:${page + 1}${scopeAll ? " scope:'all'" : ""} for the next ${RANGE_PAGE_SIZE} ---`
    : "";
  return note + formatRecallOutput(entries.map((ref) => render(ref, readMessage(file, ref))), undefined, header) + footer;
}

function runSearch(query: string, page: number, file: SessionFile, scan: Scan,
  scope: RecallScope, hints: RecallPagingHints, excludeTurn: boolean): string {
  const search = createSearch<MessageRef>(query, (ref, display) => {
    const msg = readMessage(file, ref);
    const entry = display ? render(ref, msg) : { index: ref.index, ...searchFields(msg, ref.attached) };
    return { entry, msg };
  }, file.parts);
  const skip = new Set<number>();
  let offPath = false;
  scan((ref, msg) => {
    if (excludeTurn && ref.onPath && !ref.attached) {
      if (msg.role === "user") { skip.clear(); skip.add(ref.index); }
      else if (skip.size) skip.add(ref.index);
    }
    if (!ref.onPath) offPath = true;
    if ((!ref.onPath && scope === "lineage") || (search.isPattern && excludeTurn)) search.add(ref);
    else search.add(ref, searchFields(msg, ref.attached), msg);
  });
  if (skip.size === 1) skip.clear();
  const earlier = (ref: MessageRef) => !skip.has(ref.index);
  let result = search.rank((ref) => (scope === "all" || ref.onPath) && earlier(ref));
  let note = "";
  if (!result.hits.length && scope === "lineage" && offPath) {
    const wide = search.rank(earlier);
    if (wide.hits.length) {
      result = wide;
      scope = "all";
      note = OFF_PATH_NOTE;
    }
  }
  const { hits, totalBeforeCap, truncated, display } = result;
  const inTurn = !hits.length && skip.size
    ? search.rank((ref) => scope === "all" || ref.onPath).hits.filter((h) => skip.has(h.ref.index)).length
    : 0;
  if (search.incomplete) {
    note += "Warning: some entries exceed the JavaScript string limit for this regex. Use plain keywords to include them.\n\n";
  }
  if (inTurn > 0) {
    return note + `No earlier matches for "${query}"; its ${inTurn} match${inTurn === 1 ? " is" : "es are"} in the current turn, which is already in your context.`;
  }
  // Single source of truth for page count: hits.length, the same array
  // that's actually paginated below (already floor-filtered and capped).
  const totalPages = Math.ceil(hits.length / SEARCH_PAGE_SIZE);
  const scopeSuffix = scope === "all" ? " (scope: all)" : "";
  // The hard cap can discard genuine matches; hits.length alone would then
  // understate the real total. Say so explicitly. Neutral wording ("showing",
  // not "showing top"): regex-path hits are chronological with no relevance
  // score, so "top" would falsely imply a ranking only the BM25 path has.
  const truncationNote = truncated
    ? ` — showing ${hits.length} of ${totalBeforeCap} matches, refine your query for more precise results`
    : "";

  // The hard cap creates a fixed reachable page range (1..totalPages). A page
  // beyond it isn't "no matches": say which pages exist instead of falling
  // through to formatRecallOutput's zero-hit message, which would be false.
  if (hits.length > 0 && page > totalPages) {
    return note + `Page ${page} is outside the available range 1-${totalPages} ` +
      `(${hits.length} matches${scopeSuffix}${truncationNote}). ` +
      hints.outOfRange(query, scope, totalPages, truncated);
  }

  const start = (page - 1) * SEARCH_PAGE_SIZE;
  const pageHits = hits.slice(start, start + SEARCH_PAGE_SIZE).map(display);
  const header = totalPages > 1
    ? `Page ${page}/${totalPages} (${hits.length} total matches${scopeSuffix}${truncationNote})`
    : `${hits.length} matches${scopeSuffix}${truncationNote}`;
  const around = pageHits.length > 0 && hints.aroundHit ? hints.aroundHit(pageHits[0].index, scope) : "";
  const footer = page < totalPages ? hints.nextPage(query, scope, page + 1) : "";
  return note + formatRecallOutput(pageHits, query, header) + around + footer;
}

const WRITES_FILE = /write|edit|patch/i;

/** Files worked on, plus a ready #N:path call for the first file on the page that was written. */
const runTouched = (page: number | undefined, touched: TouchedFile[]): string => {
  const text = formatTouchedOutput(touched, page);
  const start = (Math.max(1, page ?? 1) - 1) * TOUCHED_PAGE_SIZE;
  for (const tf of touched.slice(start, start + TOUCHED_PAGE_SIZE)) {
    const write = [...tf.entries].reverse().find((e) => e.drillable !== false && WRITES_FILE.test(e.toolName));
    if (!write) continue;
    const name = tf.path.replace(/\\/g, "/").split("/").pop();
    return `${text}\n--- File content at an entry: query:'#${write.index}:${name}' ---`;
  }
  return text;
};
