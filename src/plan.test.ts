import { describe, expect, test } from "bun:test";
import type { ModelMessage } from "ai";
import {
	type MemoryEvent,
	type MemoryState,
	applyMemoryEvents,
	createMemoryState,
} from "./memory";
import {
	type Measure,
	type PlanPolicy,
	analyzeMessages,
	fitToLimit,
	planMemory,
} from "./plan";
import { measureParts, renderConversation } from "./render";
import {
	RECALL_TOOLS,
	conversation,
	estimator,
	longTurn,
	sizeOf,
} from "./test-utils";
import { type IdentifiableMessage, attachIdsToMessages } from "./utils";
import { countTextTokens } from "./writer";

function measureFor(messages: IdentifiableMessage[]): Measure {
	return {
		request: (rendered) =>
			estimator.count({ messages: rendered, tools: RECALL_TOOLS }),
		text: (text) => countTextTokens(estimator, text),
		part: measureParts(estimator, messages),
	};
}

/** Every threshold off unless a test sets it. */
function policyFor(
	limit: number,
	{ thresholds, ...change }: Partial<PlanPolicy> = {},
): PlanPolicy {
	return {
		limit,
		thresholds: {
			prune: { at: 10, to: 10 },
			observe: 10,
			observeEarly: 0,
			observeEvery: 10,
			reflect: 10,
			reflectEarly: 10,
			...thresholds,
		},
		keepRecent: { turns: 0 },
		canCompact: () => true,
		canPrune: ({ part }) => part.type === "tool-result",
		minPruneTokens: 0,
		minObserveTokens: 0,
		leaseMs: 1000,
		retryAfterMs: 1000,
		...change,
	};
}

function plan(
	raw: ModelMessage[],
	policy: PlanPolicy,
	state: MemoryState = createMemoryState(),
	now = 0,
) {
	const messages = attachIdsToMessages(raw);
	return {
		messages,
		...planMemory({
			sessionId: "s",
			messages,
			analysis: analyzeMessages({
				messages,
				policy,
				measure: measureFor(messages),
			}),
			state,
			policy,
			measure: measureFor(messages),
			now,
		}),
	};
}

function stateWith(events: MemoryEvent[]): MemoryState {
	return applyMemoryEvents(createMemoryState(), events).state;
}

/** An active observation over the first `count` parts after the system message. */
function observed(raw: ModelMessage[], id: string, from: number, to: number) {
	const parts = attachIdsToMessages(raw)
		.slice(from, to)
		.flatMap((message) => message.parts.map((part) => part.id));
	return [
		{
			type: "claimed",
			record: { id, kind: "observation", partIds: parts, replaces: [] },
			at: 0,
		},
		{ type: "written", id, text: `🔴 ${id} `.repeat(50), at: 0 },
		{ type: "activated", id, at: 0 },
	] satisfies MemoryEvent[];
}

describe("planMemory", () => {
	test("under every threshold, it does nothing", () => {
		const messages = conversation(10);
		const result = plan(messages, policyFor(sizeOf(messages)));
		expect(result.events).toEqual([]);
		expect(result.foreground).toEqual([]);
		expect(result.background).toEqual([]);
	});

	test("over the prune threshold, it prunes the oldest tool results down to the target, and not the recent ones", () => {
		const messages = longTurn(10);
		const size = sizeOf(messages);
		const result = plan(
			messages,
			policyFor(size, {
				thresholds: { prune: { at: 0.9, to: 0.6 } } as PlanPolicy["thresholds"],
				keepRecent: { messages: 4 },
			}),
		);
		const pruned = result.state.pruned;
		const resultIds = result.messages
			.filter((message) => message.raw.role === "tool")
			.map((message) => message.parts[0]!.id);
		expect(pruned.length).toBeGreaterThan(0);
		expect(pruned).toEqual(resultIds.slice(0, pruned.length));
		expect(pruned).not.toContain(resultIds.at(-1));
		const rendered = renderConversation({
			messages: result.messages,
			state: result.state,
		}).messages;
		expect(sizeOf(rendered)).toBeLessThanOrEqual(size * 0.6 + 100);
	});

	test("a part stays pruned when the conversation is smaller again", () => {
		const messages = longTurn(10);
		const size = sizeOf(messages);
		const first = plan(
			messages,
			policyFor(size, {
				thresholds: { prune: { at: 0.9, to: 0.6 } } as PlanPolicy["thresholds"],
				keepRecent: { messages: 4 },
			}),
		);
		const second = plan(messages, policyFor(size * 10), first.state);
		const rendered = renderConversation({
			messages: second.messages,
			state: second.state,
		}).messages;
		expect(sizeOf(rendered)).toBeLessThan(size * 0.7);
	});

	test("over the observe threshold, it observes the unobserved compactable parts in the turn", () => {
		const messages = conversation(10);
		const result = plan(
			messages,
			policyFor(sizeOf(messages), {
				thresholds: { observe: 0.5 } as PlanPolicy["thresholds"],
			}),
		);
		expect(result.foreground).toHaveLength(1);
		const job = result.foreground[0]!;
		expect(job.type).toBe("observe");
		if (job.type !== "observe") return;
		expect(job.transcript).toContain("Question 0");
		expect(job.transcript).not.toContain("Question 9");
		expect(job.transcript).not.toContain("You are a helpful assistant");
	});

	test("over the observe threshold, a ready observation activates and no new job starts", () => {
		const messages = conversation(10);
		const ids = attachIdsToMessages(messages)
			.slice(1, 15)
			.flatMap((message) => message.parts.map((part) => part.id));
		const state = stateWith([
			{
				type: "claimed",
				record: { id: "o", kind: "observation", partIds: ids, replaces: [] },
				at: 0,
			},
			{ type: "written", id: "o", text: "🔴 short", at: 0 },
		]);
		const result = plan(
			messages,
			policyFor(sizeOf(messages), {
				thresholds: { observe: 0.5 } as PlanPolicy["thresholds"],
			}),
			state,
		);
		expect(result.events).toEqual([{ type: "activated", id: "o", at: 0 }]);
		expect(result.foreground).toEqual([]);
	});

	test("unobserved parts over observeEvery go to a background job", () => {
		const messages = conversation(10);
		const result = plan(
			messages,
			policyFor(sizeOf(messages), {
				thresholds: { observeEvery: 0.1 } as PlanPolicy["thresholds"],
			}),
		);
		expect(result.foreground).toEqual([]);
		expect(result.background.map((job) => job.type)).toEqual(["observe"]);
	});

	test("a background observation waits until the request reaches observeEarly", () => {
		const messages = conversation(10);
		const size = sizeOf(messages);
		const thresholds = (observeEarly: number) =>
			({ observeEvery: 0.1, observeEarly }) as PlanPolicy["thresholds"];
		expect(
			plan(messages, policyFor(size, { thresholds: thresholds(1.5) }))
				.background,
		).toEqual([]);
		expect(
			plan(messages, policyFor(size, { thresholds: thresholds(0.5) }))
				.background,
		).toHaveLength(1);
	});

	test("no background observation starts while pruning alone could keep the request under observeEarly", () => {
		const messages: ModelMessage[] = [
			...longTurn(10),
			{ role: "user", content: "next" },
		];
		const result = plan(
			messages,
			policyFor(sizeOf(messages), {
				thresholds: {
					observeEarly: 0.5,
					observeEvery: 0.01,
				} as PlanPolicy["thresholds"],
				keepRecent: { messages: 0 },
			}),
		);
		expect(result.background).toEqual([]);
	});

	test("when a prune is due, a ready observation activates in the same step, even under the observe threshold", () => {
		const messages = longTurn(10);
		const firstCall = attachIdsToMessages(messages)
			.slice(1, 3)
			.flatMap((message) => message.parts.map((part) => part.id));
		const state = stateWith([
			{
				type: "claimed",
				record: {
					id: "o",
					kind: "observation",
					partIds: firstCall,
					replaces: [],
				},
				at: 0,
			},
			{ type: "written", id: "o", text: "🔴 step 0", at: 0 },
		]);
		const result = plan(
			messages,
			policyFor(sizeOf(messages), {
				thresholds: {
					prune: { at: 0.9, to: 0.6 },
					observe: 2,
				} as PlanPolicy["thresholds"],
				keepRecent: { messages: 4 },
			}),
			state,
		);
		expect(result.events.map((event) => event.type)).toEqual([
			"activated",
			"pruned",
		]);
	});

	test("the observer gets a pruned part by name only", () => {
		const messages: ModelMessage[] = [
			...longTurn(4),
			{ role: "user", content: "next" },
		];
		const resultId = attachIdsToMessages(messages)[2]!.parts[0]!.id;
		const result = plan(
			messages,
			policyFor(sizeOf(messages), {
				thresholds: { observe: 0.1 } as PlanPolicy["thresholds"],
				keepRecent: { messages: 0 },
			}),
			stateWith([{ type: "pruned", partIds: [resultId] }]),
		);
		const job = result.foreground[0];
		if (job?.type !== "observe") throw new Error("expected an observation");
		expect(job.transcript).toContain(
			'<tool-result name="lookup" pruned="true" />',
		);
		expect(job.transcript).not.toContain("step 0 step 0");
		expect(job.transcript).toContain("step 1 step 1");
	});

	test("parts that another run claimed are not observed again", () => {
		const messages = conversation(10);
		const ids = attachIdsToMessages(messages)
			.slice(1, 19)
			.flatMap((message) => message.parts.map((part) => part.id));
		const state = stateWith([
			{
				type: "claimed",
				record: { id: "o", kind: "observation", partIds: ids, replaces: [] },
				at: 0,
			},
		]);
		const result = plan(
			messages,
			policyFor(sizeOf(messages), {
				thresholds: { observe: 0.5 } as PlanPolicy["thresholds"],
			}),
			state,
		);
		expect(result.foreground).toEqual([]);
		expect(result.waitFor).toEqual(["o"]);
	});

	test("an observation never spans the latest user message", () => {
		const messages: ModelMessage[] = [
			...conversation(3),
			{ role: "user", content: "Now do the long task" },
			...longTurn(4).slice(1),
		];
		const result = plan(
			messages,
			policyFor(sizeOf(messages), {
				thresholds: { observe: 0.1 } as PlanPolicy["thresholds"],
				keepRecent: { messages: 0 },
			}),
		);
		const job = result.foreground[0];
		if (job?.type !== "observe") throw new Error("expected an observation");
		expect(job.transcript).toContain("Question 2");
		expect(job.transcript).not.toContain("step 0");
	});

	test("a claim whose lease ended is released, and its parts are observed again", () => {
		const messages = conversation(10);
		const ids = attachIdsToMessages(messages)
			.slice(1, 19)
			.flatMap((message) => message.parts.map((part) => part.id));
		const state = stateWith([
			{
				type: "claimed",
				record: { id: "o", kind: "observation", partIds: ids, replaces: [] },
				at: 0,
			},
		]);
		const result = plan(
			messages,
			policyFor(sizeOf(messages), {
				thresholds: { observe: 0.5 } as PlanPolicy["thresholds"],
			}),
			state,
			5000,
		);
		expect(result.events[0]).toEqual({ type: "released", id: "o" });
		expect(result.foreground).toHaveLength(1);
	});

	test("over the reflect threshold, it reflects the active records in the turn", () => {
		const messages = conversation(10);
		const state = stateWith([
			...observed(messages, "a", 1, 5),
			...observed(messages, "b", 5, 9),
		]);
		const result = plan(
			messages,
			policyFor(sizeOf(messages), {
				thresholds: { reflect: 0.01 } as PlanPolicy["thresholds"],
			}),
			state,
		);
		const job = result.foreground[0];
		expect(job).toMatchObject({ type: "reflect", replaces: ["a", "b"] });
	});

	test("between reflectEarly and reflect, the reflection goes to the background, one at a time", () => {
		const messages = conversation(10);
		const records = [
			...observed(messages, "a", 1, 5),
			...observed(messages, "b", 5, 9),
		];
		const policy = policyFor(sizeOf(messages), {
			thresholds: { reflectEarly: 0.01 } as PlanPolicy["thresholds"],
		});
		const first = plan(messages, policy, stateWith(records));
		expect(first.background.map((job) => job.type)).toEqual(["reflect"]);

		const claimed = stateWith([
			...records,
			{
				type: "claimed",
				record: {
					id: "r",
					kind: "reflection",
					partIds: [],
					replaces: ["a", "b"],
				},
				at: 0,
			},
		]);
		expect(plan(messages, policy, claimed).background).toEqual([]);
	});

	test("a failed job is not tried again until retryAfterMs has passed", () => {
		const messages = conversation(10);
		const records = [
			...observed(messages, "a", 1, 5),
			...observed(messages, "b", 5, 9),
			{
				type: "claimed",
				record: {
					id: "r",
					kind: "reflection",
					partIds: [],
					replaces: ["a", "b"],
				},
				at: 0,
			},
			{ type: "failed", id: "r", at: 0 },
		] satisfies MemoryEvent[];
		const policy = policyFor(sizeOf(messages), {
			thresholds: { reflect: 0.01 } as PlanPolicy["thresholds"],
		});
		expect(plan(messages, policy, stateWith(records), 500).foreground).toEqual(
			[],
		);
		expect(
			plan(messages, policy, stateWith(records), 5000).foreground,
		).toHaveLength(1);
	});
});

describe("fitToLimit", () => {
	test("replaces the oldest parts until the request fits, and keeps the latest user message", () => {
		const raw: ModelMessage[] = [
			...longTurn(6),
			{ role: "user", content: "Summarize it" },
		];
		const messages = attachIdsToMessages(raw);
		const measure = measureFor(messages);
		const limit = Math.round(sizeOf(raw) / 2);
		const extra = fitToLimit({
			messages,
			state: createMemoryState(),
			limit,
			measure,
		});
		const rendered = renderConversation({
			messages,
			state: createMemoryState(),
			cuts: extra,
		}).messages;
		expect(sizeOf(rendered)).toBeLessThanOrEqual(limit);
		expect(extra.has(messages[2]!.parts[0]!.id)).toBe(true);
		expect(extra.has(messages.at(-1)!.parts[0]!.id)).toBe(false);
		expect(extra.has(messages.at(-2)!.parts[0]!.id)).toBe(false);
	});
});
