import { createUsageEstimator } from "@tokenxl/count";
import type { ModelMessage } from "ai";
import { Prunella } from "./index";
import type { MemoryStorage } from "./index";
import type { MemoryState } from "./memory";
import type { MemoryWriter } from "./writer";

/** The token estimator for tests, with the default profile. */
export const estimator = createUsageEstimator();

/** Storage in memory, with compare-and-set. */
export function createInMemoryStorage(): MemoryStorage & {
	stored: Map<string, { state: MemoryState; version: number }>;
} {
	const stored = new Map<string, { state: MemoryState; version: number }>();
	return {
		stored,
		load: async ({ sessionId }) => stored.get(sessionId),
		save: async ({ sessionId, state, expectedVersion }) => {
			if (stored.get(sessionId)?.version !== expectedVersion) return false;
			stored.set(sessionId, { state, version: (expectedVersion ?? 0) + 1 });
			return true;
		},
	};
}

/**
 * A writer that records its inputs. Observations are "🔴 observation n";
 * reflections are the next of `reflections`, or "🔴 reflected".
 */
export function createRecordingWriter({
	reflections = [],
	observeDelay,
	observeError,
}: {
	reflections?: string[];
	observeDelay?: Promise<void>;
	observeError?: Error;
} = {}) {
	const calls = {
		observe: [] as Parameters<MemoryWriter["observe"]>[0][],
		reflect: [] as Parameters<MemoryWriter["reflect"]>[0][],
	};
	const writer: MemoryWriter = {
		observe: async (input) => {
			calls.observe.push(input);
			const n = calls.observe.length;
			await observeDelay;
			if (observeError) throw observeError;
			return { text: `🔴 observation ${n}`, currentTask: `task ${n}` };
		},
		reflect: async (input) => {
			calls.reflect.push(input);
			const text = reflections[calls.reflect.length - 1] ?? reflections.at(-1);
			return { text: text ?? "🔴 reflected" };
		},
	};
	return { writer, calls };
}

/** A conversation of `turns` question and answer pairs. */
export function conversation(turns: number): ModelMessage[] {
	const messages: ModelMessage[] = [
		{ role: "system", content: "You are a helpful assistant." },
	];
	for (let i = 0; i < turns; i++) {
		messages.push(
			{ role: "user", content: `Question ${i}: ${"x".repeat(200)}` },
			{
				role: "assistant",
				content: [{ type: "text", text: `Answer ${i}: ${"y".repeat(200)}` }],
			},
		);
	}
	return messages;
}

/** One user turn with `steps` tool calls, each returning a large result. */
export function longTurn(steps: number): ModelMessage[] {
	const messages: ModelMessage[] = [
		{ role: "user", content: "Show me everything you can do" },
	];
	for (let step = 0; step < steps; step++) {
		const toolCallId = `call-${step}`;
		messages.push(
			{
				role: "assistant",
				content: [
					{
						type: "tool-call",
						toolCallId,
						toolName: "lookup",
						input: { step },
					},
				],
			},
			{
				role: "tool",
				content: [
					{
						type: "tool-result",
						toolCallId,
						toolName: "lookup",
						output: { type: "text", value: `step ${step} `.repeat(300) },
					},
				],
			},
		);
	}
	return messages;
}

/** Tokens of a request with these messages and `recall`. */
export function sizeOf(messages: ModelMessage[]): number {
	return estimator.count({ messages, tools: RECALL_TOOLS });
}

export const RECALL_TOOLS = new Prunella({
	estimator,
	storage: createInMemoryStorage(),
	writer: createRecordingWriter().writer,
	limit: 1,
}).tools;

export function textOf(message: ModelMessage | undefined): string {
	if (!message) return "";
	if (typeof message.content === "string") return message.content;
	return message.content
		.map((part) => {
			if (part.type === "text") return part.text;
			if (part.type === "tool-result" && part.output.type === "text") {
				return part.output.value;
			}
			return "";
		})
		.join("");
}
