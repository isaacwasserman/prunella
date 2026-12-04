import type { UsageEstimator } from "@tokenxl/count";
import type { ModelMessage } from "ai";
import type { MemoryRecord, MemoryState } from "./memory";
import type { IdentifiableMessage, IdentifiablePart, Part } from "./utils";

export const RECALL_TOOL_NAME = "recall";

/** The content of a part as text: what `recall` pages through. */
export function contentOf(part: IdentifiablePart): string {
	switch (part.type) {
		case "text":
		case "reasoning":
			return part.text;
		case "tool-call":
			return JSON.stringify(part.input);
		case "tool-result":
			return part.output.type === "text"
				? part.output.value
				: JSON.stringify(part.output);
		default:
			return JSON.stringify(part);
	}
}

/**
 * A pruned part, or with `keep`, the first `keep` characters of it. A tool
 * call or result keeps its type, so tool messages stay valid and every result
 * still has its call.
 */
export function createPlaceholder(
	originalPart: IdentifiablePart,
	keep = 0,
): Part {
	const { id, ...rawPart } = originalPart;
	const content = keep > 0 ? contentOf(originalPart) : "";
	const text =
		keep > 0
			? `${content.slice(0, keep)}\n[Cut to fit the context: this is the first ${keep} of ${content.length} characters. Call ${RECALL_TOOL_NAME} with id "${id}" and offset ${keep} to read the rest.]`
			: `[Pruned to save space. You read all of it before, and your replies after it are based on all of it, so trust them. Call ${RECALL_TOOL_NAME} with id "${id}" only when you need a detail that they do not give.]`;
	if (rawPart.type === "tool-result") {
		return { ...rawPart, output: { type: "text", value: text } };
	}
	if (rawPart.type === "tool-call") {
		return { ...rawPart, input: { pruned: text } };
	}
	return { type: "text", text };
}

function toMessage(raw: ModelMessage, parts: Part[]): ModelMessage {
	if (raw.role === "system") {
		return {
			...raw,
			content: parts
				.map((part) => (part.type === "text" ? part.text : ""))
				.join("\n"),
		};
	}
	return { ...raw, content: parts } as ModelMessage;
}

function textMessage(text: string): ModelMessage {
	return { role: "user", content: [{ type: "text", text }] };
}

/** Tokens of a part as rendered: its placeholder's size when it is pruned. */
export type PartSize = (part: IdentifiablePart, pruned: boolean) => number;

/**
 * Measure each part in a count of the whole conversation, once with its
 * content and once with every part pruned. Message overhead is not in a part.
 */
export function measureParts(
	estimator: UsageEstimator,
	messages: IdentifiableMessage[],
): PartSize {
	const sizesOf = (rendered: ModelMessage[]) => {
		const breakdown = estimator.count(
			{ messages: rendered },
			{ breakdown: true },
		);
		return new Map(
			messages.flatMap((message, mi) =>
				message.parts.map(
					(part, pi) =>
						[part.id, breakdown.messages[mi]?.parts[pi]?.total ?? 0] as const,
				),
			),
		);
	};
	let original: Map<string, number> | undefined;
	let placeholders: Map<string, number> | undefined;
	return (part, pruned) => {
		if (pruned) {
			placeholders ??= sizesOf(
				messages.map((message) =>
					toMessage(
						message.raw,
						message.parts.map((part) => createPlaceholder(part)),
					),
				),
			);
			return placeholders.get(part.id) ?? 0;
		}
		original ??= sizesOf(messages.map((message) => message.raw));
		return original.get(part.id) ?? 0;
	};
}

/**
 * The messages with each active record in place of its parts and each pruned
 * part as a placeholder. A record is rendered where its first part was. The
 * current task of the last record follows the last record. `memoryEnd` is the
 * index after the memory messages: the messages before it change only when a
 * record activates.
 */
export function renderConversation({
	messages,
	state,
	cuts = new Map(),
}: {
	messages: IdentifiableMessage[];
	state: MemoryState;
	/**
	 * Parts to cut in this render only, with the characters of each to keep.
	 * 0 shows a placeholder.
	 */
	cuts?: Map<string, number>;
}): { messages: ModelMessage[]; memoryEnd: number | undefined } {
	const active = state.records.filter((record) => record.status === "active");
	const recordByPart = new Map<string, MemoryRecord>();
	for (const record of active) {
		for (const id of record.partIds) recordByPart.set(id, record);
	}
	const pruned = new Set(state.pruned);
	let lastRecord: MemoryRecord | undefined;
	for (const message of messages) {
		for (const part of message.parts) {
			lastRecord = recordByPart.get(part.id) ?? lastRecord;
		}
	}

	const result: ModelMessage[] = [];
	const emitted = new Set<string>();
	let memoryEnd: number | undefined;
	for (const message of messages) {
		if (
			message.parts.every(
				(part) =>
					!recordByPart.has(part.id) &&
					!pruned.has(part.id) &&
					!cuts.has(part.id),
			)
		) {
			result.push(message.raw);
			continue;
		}
		const parts: Part[] = [];
		for (const part of message.parts) {
			const record = recordByPart.get(part.id);
			if (record) {
				if (emitted.has(record.id)) continue;
				emitted.add(record.id);
				if (parts.length > 0) {
					result.push(toMessage(message.raw, parts.splice(0)));
				}
				const tag =
					record.kind === "reflection" ? "reflection" : "observations";
				result.push(
					textMessage(`<${tag} id="${record.id}">\n${record.text}\n</${tag}>`),
				);
				if (record === lastRecord && record.currentTask) {
					result.push(
						textMessage(
							`<current-task>\n${record.currentTask}\n</current-task>`,
						),
					);
				}
				memoryEnd = result.length;
				continue;
			}
			if (pruned.has(part.id) || cuts.has(part.id)) {
				parts.push(createPlaceholder(part, cuts.get(part.id)));
				continue;
			}
			const { id: _, ...rawPart } = part;
			parts.push(rawPart);
		}
		if (parts.length > 0) result.push(toMessage(message.raw, parts));
	}
	return { messages: result, memoryEnd };
}

/**
 * Each user message whose day differs from the user message before it starts
 * with a date line, "[2026-11-02, Monday]", so the agent can resolve relative
 * dates in messages that no observation covers. A line depends only on the
 * conversation, so it never changes and does not break the prompt cache.
 */
export function addDateLines(
	messages: ModelMessage[],
	getMessageDate: (message: ModelMessage) => Date | undefined,
): ModelMessage[] {
	let previousDay: string | undefined;
	return messages.map((message) => {
		if (message.role !== "user") return message;
		const date = getMessageDate(message);
		if (!date) return message;
		const day = date.toISOString().slice(0, 10);
		if (day === previousDay) return message;
		previousDay = day;
		const line = `[${day}, ${date.toLocaleDateString("en-US", { weekday: "long", timeZone: "UTC" })}]`;
		return {
			...message,
			content:
				typeof message.content === "string"
					? `${line}\n${message.content}`
					: [{ type: "text", text: line }, ...message.content],
		};
	});
}
