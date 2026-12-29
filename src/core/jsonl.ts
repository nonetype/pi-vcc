import { randomUUID } from "node:crypto";
import { closeSync, openSync, readSync } from "node:fs";
import { largeRecord, readBytes, stringParts } from "./large-record";

export interface RecordLocation {
  offset: number;
  length: number;
}

export interface SessionFile {
  readonly exists: boolean;
  scan(visit: (entry: any, at: RecordLocation) => void): void;
  read(at: RecordLocation): any;
  parts(text: string): Iterable<string>;
}

const BLOCK = 512 * 1024;

export function withSessionFile<T>(path: string, use: (file: SessionFile) => T, eager = false): T {
  let fd: number;
  try {
    fd = openSync(path, "r");
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code !== "ENOENT") throw err;
    // Pi hasn't persisted a new session yet.
    return use({ exists: false, scan() {}, read: () => undefined, parts: (text) => [text] });
  }
  const block = Buffer.allocUnsafe(BLOCK);
  const scratch = Buffer.allocUnsafe(BLOCK);
  let marker: string | undefined;
  let lastLarge: { at: RecordLocation; entry: unknown } | undefined;
  function parse(at: RecordLocation, bytes?: Buffer) {
    if (at.length > BLOCK) {
      if (eager) return JSON.parse(readBytes(fd, Buffer.allocUnsafe(at.length), at.offset).toString("utf8"));
      if (lastLarge?.at === at) return lastLarge.entry;
      marker ??= `\u0000${randomUUID()}:`;
      const entry = largeRecord(fd, at, marker);
      lastLarge = { at, entry };
      return entry;
    }
    return JSON.parse((bytes ?? readBytes(fd, scratch.subarray(0, at.length), at.offset)).toString("utf8"));
  }
  function scan(visit: (entry: any, at: RecordLocation) => void) {
    function line(offset: number, length: number, bytes?: Buffer) {
      if (!length) return;
      const at = { offset, length };
      let entry;
      try { entry = parse(at, bytes); } catch (err) {
        // As in the old line reader, a record whose JSON structure itself
        // cannot fit a JS string must not hide the rest of the session.
        if (err instanceof SyntaxError || (err as NodeJS.ErrnoException).code === "ERR_STRING_TOO_LONG" ||
            (err instanceof RangeError && err.message === "Invalid string length")) return;
        throw err;
      }
      if (entry) visit(entry, at);
    }
    let offset = 0;
    let start = 0;
    for (;;) {
      const n = readSync(fd, block, 0, BLOCK, offset);
      if (!n) break;
      const bytes = block.subarray(0, n);
      for (let end = bytes.indexOf(10); end !== -1; end = bytes.indexOf(10, end + 1)) {
        line(start, offset + end - start, start < offset ? undefined : bytes.subarray(start - offset, end));
        start = offset + end + 1;
      }
      offset += n;
    }
    line(start, offset - start);
  }
  try {
    return use({
      exists: true, scan, read: parse,
      parts: (text) => marker && text.includes(marker) ? stringParts(fd, marker, text) : [text],
    });
  } finally {
    closeSync(fd);
  }
}
