import type { Message } from "@earendil-works/pi-ai";
import { extensionMessage, renderExtensionMessage, renderMessage, type RenderedEntry } from "./render-entries";
import { withSessionFile, type RecordLocation, type SessionFile } from "./jsonl";
import { createGlobalIndexBuilder, isExtensionMessageEntry, isHiddenFromRecall } from "./global-indices";
import { textOf } from "./content";

export interface MessageRef {
  at: RecordLocation;
  index: number;
  attached: boolean;
  onPath: boolean;
  role: string;
  toolCallId?: string;
}

export const readMessage = (file: SessionFile, ref: MessageRef): Message => {
  const entry = file.read(ref.at);
  return ref.attached ? extensionMessage(entry) : entry.message;
};

export const render = (ref: MessageRef, msg: Message, full = false): RenderedEntry => {
  if (!ref.attached) return renderMessage(msg, ref.index, full);
  const entry = renderExtensionMessage(msg, ref.index, full);
  if (!entry) throw new Error("Empty attached message");
  return entry;
};

export function scanMessages(
  file: SessionFile,
  lineage: Set<string> | undefined,
  skipTypes: readonly string[] | undefined,
  visit: (ref: MessageRef, msg: Message) => void,
) {
  const places = createGlobalIndexBuilder();
  const waiting = new Map<string, RecordLocation>();
  const attached = (entry: any, at: RecordLocation, index: number) => {
    const msg = extensionMessage(entry);
    let visible = false;
    for (const part of file.parts(textOf(msg.content))) {
      if (part.trim()) { visible = true; break; }
    }
    if (!visible) return;
    visit({ at, index, attached: true, onPath: !lineage || lineage.has(entry.id), role: "custom" }, msg);
  };
  file.scan((entry, at) => {
    const place = places.add(entry);
    if (place.index === undefined) {
      if (!skipTypes || !isExtensionMessageEntry(entry) || skipTypes.includes(entry.customType)) return;
      if (place.after !== undefined) attached(entry, at, place.after);
      else if (typeof entry.id === "string") waiting.set(entry.id, at);
      return;
    }
    for (const id of place.before ?? []) {
      const held = waiting.get(id);
      if (!held) continue;
      waiting.delete(id);
      attached(file.read(held), held, place.index);
    }
    const msg = entry.message;
    if (isHiddenFromRecall(msg)) return;
    visit({
      at, index: place.index, attached: false, onPath: !lineage || lineage.has(entry.id),
      role: msg.role, toolCallId: msg.toolCallId,
    }, msg);
  });
}

export const loadAllMessages = (
  sessionFile: string,
  full: boolean,
  allowedEntryIds?: Set<string>,
  extensionMessages?: { skipTypes: readonly string[] },
) => withSessionFile(sessionFile, (file) => {
  const rendered: RenderedEntry[] = [];
  const rawMessages: Message[] = [];
  scanMessages(file, allowedEntryIds, extensionMessages?.skipTypes, (ref, msg) => {
    if (!ref.onPath) return;
    rendered.push(render(ref, msg, full));
    rawMessages.push(msg);
  });
  return { rendered, rawMessages };
}, true);
