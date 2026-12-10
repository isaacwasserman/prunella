import { createHash } from "node:crypto";
import type { ModelMessage } from "ai";
import { urlAlphabet } from "nanoid";

export type Part = Exclude<ModelMessage["content"], string>[number];

export type IdentifiablePart = Part & {
	id: string;
};

export type IdentifiableMessage = {
	raw: ModelMessage;
	parts: IdentifiablePart[];
};

// Gives a deterministic nanoid-style ID: the same input always gives the same ID.
export function shortHashString(str: string, size = 8): string {
	const bytes = createHash("sha256").update(str).digest();
	let id = "";
	for (let i = 0; i < size; i++) {
		id += urlAlphabet[bytes[i]! & 63];
	}
	return id;
}

/** A message's parts; string content is one text part. */
export function partsOf(message: ModelMessage): Part[] {
	return typeof message.content === "string"
		? [{ type: "text", text: message.content }]
		: message.content;
}

/**
 * The fields that identify a part. Provider fields are left out, and a tool
 * call or result is known by its call ID, so a message keeps its IDs when it
 * is stored and converted again.
 */
function canonicalPart(part: Part | null): unknown {
	if (!part) return null;
	switch (part.type) {
		case "text":
		case "reasoning":
			return { type: part.type, text: part.text };
		case "tool-call":
		case "tool-result":
			return {
				type: part.type,
				toolCallId: part.toolCallId,
				toolName: part.toolName,
			};
		default: {
			const {
				providerOptions: _,
				providerMetadata: __,
				...content
			} = part as Part & {
				providerOptions?: unknown;
				providerMetadata?: unknown;
			};
			return content;
		}
	}
}

function canonicalMessage(message: ModelMessage | null): unknown {
	if (!message) return null;
	return { role: message.role, parts: partsOf(message).map(canonicalPart) };
}

export function getMessagePartIdentity({
	messages,
	messageIndex,
	partIndex,
}: {
	messages: ModelMessage[];
	messageIndex: number;
	partIndex: number;
}): string {
	const previousMessage = messageIndex > 0 ? messages[messageIndex - 1]! : null;
	const parts = partsOf(messages[messageIndex]!);
	return shortHashString(
		JSON.stringify(canonicalMessage(previousMessage)) +
			JSON.stringify(canonicalPart(parts[partIndex - 1] ?? null)) +
			JSON.stringify(canonicalPart(parts[partIndex] ?? null)),
	);
}

/**
 * Gives each part an ID that is unique in the conversation. Two parts can
 * have the same content and neighbors (for example two runs of empty
 * reasoning parts), so a repeated identity gets its occurrence number. The
 * first occurrence keeps the plain identity, and parts are numbered from the
 * start, so appending messages does not change earlier IDs.
 */
export function attachIdsToMessages(
	messages: ModelMessage[],
): IdentifiableMessage[] {
	const occurrences = new Map<string, number>();
	return messages.map((message, messageIndex) => ({
		parts: partsOf(message).map((part, partIndex) => {
			const identity = getMessagePartIdentity({
				messages,
				messageIndex,
				partIndex,
			});
			const occurrence = occurrences.get(identity) ?? 0;
			occurrences.set(identity, occurrence + 1);
			return {
				...part,
				id:
					occurrence === 0
						? identity
						: shortHashString(`${identity}#${occurrence}`),
			};
		}),
		raw: message,
	}));
}

/** Tokens of the parts after a part, by message and part index. */
export type TokensAfter = (messageIndex: number, partIndex: number) => number;

export function tokensAfterParts(
	messages: IdentifiableMessage[],
	sizeOf: (part: IdentifiablePart) => number,
): TokensAfter {
	const after = messages.map((message) => message.parts.map(() => 0));
	let total = 0;
	for (let mi = messages.length - 1; mi >= 0; mi--) {
		const parts = messages[mi]!.parts;
		for (let pi = parts.length - 1; pi >= 0; pi--) {
			after[mi]![pi] = total;
			total += sizeOf(parts[pi]!);
		}
	}
	return (messageIndex, partIndex) => after[messageIndex]?.[partIndex] ?? 0;
}
