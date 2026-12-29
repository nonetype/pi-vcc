/** The text source is replayable. A single value in a session can exceed
 * V8's string limit, so do not join parts for ordinary keyword searches. */
export type TextParts = (text: string) => Iterable<string>;

const BASE64_MIN = 1000;
const BASE64 = new Uint8Array(128);
for (const c of "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=") BASE64[c.charCodeAt(0)] = 1;
const SPACE = new Uint8Array(65536);
for (let i = 0; i < SPACE.length; i++) if (/\s/.test(String.fromCharCode(i))) SPACE[i] = 1;

function spaces(s: string, previous: number): number {
  let count = 0;
  for (let i = 0; i < s.length; i++) {
    const space = SPACE[s.charCodeAt(i)];
    count += space & ~previous;
    previous = space;
  }
  return count;
}

/** Find encoded runs without retrying a 1000-character regex at every
 * position. A non-alphabet character rules out every start in the preceding
 * 999 characters. Carry only counts across chunk boundaries. */
export function inspectText(prefix: string, text: string, suffix: string, parts: TextParts) {
  let length = 1 + spaces(prefix, 0);
  let space = 1;
  let offset = 0;
  let run = 0, digits = 0, upper = 0, lower = 0;
  const encoded: number[] = [];
  function finish(end: number) {
    if (run >= BASE64_MIN && digits >= run * 0.05 && upper >= run * 0.15 && lower >= run * 0.15) {
      encoded.push(end - run, end);
    }
    run = digits = upper = lower = 0;
  }
  for (const s of parts(text)) {
    if (!s.length) continue;
    length += spaces(s, space);
    space = SPACE[s.charCodeAt(s.length - 1)];
    let i = 0;
    while (i < s.length) {
      if (!run) {
        let k = Math.min(i + BASE64_MIN, s.length) - 1;
        while (k >= i && BASE64[s.charCodeAt(k)]) k--;
        if (k >= i) { i = k + 1; continue; }
      }
      while (i < s.length) {
        const c = s.charCodeAt(i);
        if (!BASE64[c]) break;
        if (c >= 48 && c <= 57) digits++;
        else if (c >= 65 && c <= 90) upper++;
        else if (c >= 97 && c <= 122) lower++;
        run++;
        i++;
      }
      if (i < s.length) { finish(offset + i); i++; }
    }
    offset += s.length;
  }
  finish(offset);
  length += spaces(suffix, space);
  return { length, encoded };
}

export function* filteredText(text: string, parts: TextParts, encoded: number[]) {
  let offset = 0;
  let next = 0;
  for (const chunk of parts(text)) {
    let i = 0;
    while (next < encoded.length && encoded[next] < offset + chunk.length) {
      const start = encoded[next] - offset;
      if (start >= 0) yield chunk.slice(i, start) + "…";
      i = encoded[next + 1] - offset;
      if (i > chunk.length) break;
      next += 2;
    }
    if (i < chunk.length) yield chunk.slice(i);
    offset += chunk.length;
  }
}

/** Global, non-overlapping literal matches, with JS /i case folding. Keep
 * only the unfinished suffix; a match ending in the last chunk is counted once. */
export function frequencies(chunks: Iterable<string>, terms: RegExp[], widths: number[], pattern = false) {
  const counts = new Array<number>(terms.length).fill(0);
  const tails = new Array<string>(terms.length).fill("");
  for (const chunk of chunks) {
    for (let i = 0; i < terms.length; i++) {
      const re = terms[i];
      const hay = tails[i] + chunk;
      re.lastIndex = 0;
      let end = 0;
      if (pattern) {
        // A match inside the overlap can change when more input arrives
        // (e.g. an optional character or a longer alternative).
        const boundary = widths[i] ? hay.length - widths[i] + 1 : Infinity;
        let match;
        while ((match = re.exec(hay)) && match.index < boundary) {
          counts[i]++;
          if (!match[0].length) re.lastIndex++;
          end = re.lastIndex;
        }
        if (widths[i]) tails[i] = hay.slice(Math.max(0, end, boundary));
        continue;
      }
      while (re.test(hay)) {
        counts[i]++;
        end = re.lastIndex;
      }
      if (widths[i] > 1) tails[i] = hay.slice(Math.max(end, hay.length - widths[i] + 1));
    }
  }
  if (pattern) {
    for (let i = 0; i < terms.length; i++) {
      if (!widths[i]) continue;
      const re = terms[i];
      re.lastIndex = 0;
      let match;
      while ((match = re.exec(tails[i]))) {
        counts[i]++;
        if (!match[0].length) re.lastIndex++;
      }
    }
  }
  return counts;
}

/** For unanchored patterns of bounded width, every match is wholly inside
 * a chunk or starts in the last width - 1 positions of a preceding chunk. */
export function matchesParts(chunks: Iterable<string>, re: RegExp, width: number) {
  let tail = "";
  for (const chunk of chunks) {
    const text = tail + chunk;
    if (re.test(text)) return true;
    if (width > 1) tail = text.slice(1 - width);
  }
  return false;
}
