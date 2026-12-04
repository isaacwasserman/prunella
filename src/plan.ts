import type { ModelMessage } from "ai";
import { type PartAge, partIsOlderThan } from "./age";
import {
	type MemoryEvent,
	type MemoryRecord,
	type MemoryState,
	applyMemoryEvent,
	canActivate,
	coveredPartIds,
	heldPartIds,
} from "./memory";
import { type PartSize, contentOf, renderConversation } from "./render";
import {
	type IdentifiableMessage,
	type IdentifiablePart,
	shortHashString,
	tokensAfterParts,
} from "./utils";
import { formatTimestamp } from "./writer";

/** Fractions of `limit`. */
export type Thresholds = {
	/** Prune when the request reaches `at`, down to `to`. */
	prune: { at: number; to: number };
	/** Observe in the turn when the request reaches this, if no observation is ready. */
	observe: number;
	/**
	 * Observe in the background when the request, with every prunable part
	 * pruned, reaches `observeEarly`, and unobserved compactable parts reach
	 * `observeEvery`. While pruning alone can keep the request small, no
	 * model call is spent.
	 */
	observeEarly: number;
	observeEvery: number;
	/** Reflect in the turn when the active records reach this, if no reflection is ready. */
	reflect: number;
	/** Reflect in the background when the active records reach this. */
	reflectEarly: number;
};

/** Everything a part predicate can look at. */
export type PartContext = {
	messages: ModelMessage[];
	message: ModelMessage;
	messageIndex: number;
	part: IdentifiablePart;
	partIndex: number;
};

export type PlanPolicy = {
	/** Tokens of the whole request: instructions, tools, and messages. */
	limit: number;
	thresholds: Thresholds;
	/** Parts this recent are never pruned or compacted. */
	keepRecent: PartAge;
	canCompact: (context: PartContext) => boolean;
	canPrune: (context: PartContext) => boolean;
	/** A part smaller than this is not worth a placeholder. */
	minPruneTokens: number;
	/** Fewer unobserved tokens than this are not worth an observation in the turn. */
	minObserveTokens: number;
	/** A claimed record whose job has not ended after this is released. */
	leaseMs: number;
	/** A failed job is not tried again until this has passed. */
	retryAfterMs: number;
};

export type ObserveJob = {
	type: "observe";
	sessionId: string;
	recordId: string;
	partIds: string[];
	transcript: string;
	priorObservations: string[];
	observedAt: number;
};

export type ReflectJob = {
	type: "reflect";
	sessionId: string;
	recordId: string;
	replaces: string[];
	observations: string[];
	currentTask?: string;
	targetTokens: number;
};

/** Plain data, so a host can queue it and run it in another process. */
export type MemoryJob = ObserveJob | ReflectJob;

/** The event that claims a job's record. */
export function claimFor(job: MemoryJob, at: number): MemoryEvent {
	return {
		type: "claimed",
		record: {
			id: job.recordId,
			kind: job.type === "observe" ? "observation" : "reflection",
			partIds: job.type === "observe" ? job.partIds : [],
			replaces: job.type === "reflect" ? job.replaces : [],
		},
		at,
	};
}

export type Measure = {
	/** Tokens of the whole request with these messages. */
	request: (messages: ModelMessage[]) => number;
	text: (text: string) => number;
	part: PartSize;
};

export type Plan = {
	/** Events to commit now: releases, activations, and pruning. */
	events: MemoryEvent[];
	/** Jobs that the turn waits for. */
	foreground: MemoryJob[];
	/** Jobs to schedule. */
	background: MemoryJob[];
	/** Claimed records that the turn would wait for, if they run in this process. */
	waitFor: string[];
	/** The state after `events`. */
	state: MemoryState;
};

/** What `planMemory` needs from the messages. It depends only on them, so compute it once per request. */
export type MessageAnalysis = {
	/** Parts older than `keepRecent`, oldest first. The latest user message is never one. */
	older: PartContext[];
	/** The IDs of the parts that may be observed. */
	compactable: Set<string>;
	/** Parts that the policy lets be pruned, oldest first, with the tokens each saves. */
	prunable: { id: string; savings: number }[];
};

export function analyzeMessages({
	messages,
	policy,
	measure,
}: {
	messages: IdentifiableMessage[];
	policy: PlanPolicy;
	measure: Measure;
}): MessageAnalysis {
	const older = partsOlderThanKeepRecent({ messages, policy, measure });
	return {
		older,
		compactable: new Set(
			pairToolParts(older.filter((context) => policy.canCompact(context))),
		),
		prunable: older.flatMap((context) => {
			const original = measure.part(context.part, false);
			const savings = original - measure.part(context.part, true);
			return policy.canPrune(context) &&
				original >= policy.minPruneTokens &&
				savings > 0
				? [{ id: context.part.id, savings }]
				: [];
		}),
	};
}

/**
 * Decides what to do for one request, with no I/O. The cheapest step comes
 * first: activate what background jobs wrote, prune, observe, and reflect.
 * While an observation runs in the turn, the next plan decides on reflection.
 */
export function planMemory({
	sessionId,
	messages,
	analysis,
	state,
	policy,
	measure,
	now,
	getMessageDate,
}: {
	sessionId: string;
	messages: IdentifiableMessage[];
	analysis: MessageAnalysis;
	state: MemoryState;
	policy: PlanPolicy;
	measure: Measure;
	now: number;
	getMessageDate?: (message: ModelMessage) => Date | undefined;
}): Plan {
	const events: MemoryEvent[] = [];
	const commit = (event: MemoryEvent) => {
		const next = applyMemoryEvent(state, event);
		if (!next) return;
		state = next;
		events.push(event);
	};
	const { limit, thresholds } = policy;
	let sized: { state: MemoryState; size: number } | undefined;
	const requestSize = () => {
		if (sized?.state !== state) {
			sized = {
				state,
				size: measure.request(renderConversation({ messages, state }).messages),
			};
		}
		return sized.size;
	};
	const plan = (
		jobs: Partial<Pick<Plan, "foreground" | "background" | "waitFor">>,
	): Plan => ({
		events,
		foreground: [],
		background: [],
		waitFor: [],
		...jobs,
		state,
	});

	for (const record of state.records) {
		const age = now - record.updatedAt;
		if (
			(record.status === "claimed" && age > policy.leaseMs) ||
			(record.status === "failed" && age > policy.retryAfterMs) ||
			(record.status === "ready" && !canActivate(state, record))
		) {
			commit({ type: "released", id: record.id });
		}
	}

	/**
	 * A prune or an activation changes the messages after it, so the prompt
	 * cache misses from there. When one is due, all are done in the same step.
	 */
	const breaking =
		requestSize() >= thresholds.prune.at * limit ||
		requestSize() >= thresholds.observe * limit;
	if (breaking) {
		for (const record of state.records) {
			if (record.status === "ready") {
				commit({ type: "activated", id: record.id, at: now });
			}
		}
	}
	const prunable = () => {
		const pruned = new Set(state.pruned);
		const covered = coveredPartIds(state);
		return analysis.prunable.filter(
			({ id }) => !pruned.has(id) && !covered.has(id),
		);
	};
	if (breaking && requestSize() > thresholds.prune.to * limit) {
		let size = requestSize();
		const chosen: string[] = [];
		for (const { id, savings } of prunable()) {
			if (size <= thresholds.prune.to * limit) break;
			chosen.push(id);
			size -= savings;
		}
		if (chosen.length > 0) commit({ type: "pruned", partIds: chosen });
	}

	const ordered = orderRecords(state.records, messages);
	const hasFailed = (kind: MemoryRecord["kind"]) =>
		state.records.some(
			(record) => record.kind === kind && record.status === "failed",
		);
	const parts = hasFailed("observation")
		? []
		: unobservedRun({ messages, analysis, state });
	const observeJob = (): ObserveJob => {
		const partIds = parts.map((part) => part.id);
		return {
			type: "observe",
			sessionId,
			recordId: `obs-${shortHashString(partIds.join(","), 12)}`,
			partIds,
			transcript: serializeParts({
				messages,
				partIds,
				getMessageDate,
				pruned: new Set(state.pruned),
			}),
			priorObservations: ordered
				.filter(
					(record) =>
						record.status === "active" ||
						(record.status === "ready" && record.kind === "observation"),
				)
				.map((record) => record.text),
			observedAt: now,
		};
	};
	const unobservedTokens = parts.reduce(
		(total, part) => total + measure.part(part, false),
		0,
	);
	const background: MemoryJob[] = [];
	const waitFor: string[] = [];
	if (requestSize() >= thresholds.observe * limit) {
		waitFor.push(
			...state.records
				.filter(
					(record) =>
						record.kind === "observation" && record.status === "claimed",
				)
				.map((record) => record.id),
		);
		if (parts.length > 0 && unobservedTokens >= policy.minObserveTokens) {
			return plan({ foreground: [observeJob()], waitFor });
		}
	} else if (
		parts.length > 0 &&
		unobservedTokens >= thresholds.observeEvery * limit &&
		/* While pruning alone can keep the request small, no model call is spent. */
		requestSize() -
			prunable().reduce((total, { savings }) => total + savings, 0) >=
			thresholds.observeEarly * limit
	) {
		background.push(observeJob());
	}

	const active = ordered.filter((record) => record.status === "active");
	const canReflect =
		active.length > 1 || active.some((record) => record.kind === "observation");
	const memoryTokens = measure.text(
		active.map((record) => record.text).join("\n"),
	);
	const reflections = state.records.filter(
		(record) => record.kind === "reflection",
	);
	const reflectJob = (): ReflectJob => {
		const replaces = active.map((record) => record.id);
		return {
			type: "reflect",
			sessionId,
			recordId: `ref-${shortHashString(replaces.join(","), 12)}`,
			replaces,
			observations: active.map((record) => record.text),
			currentTask: active.at(-1)?.currentTask,
			targetTokens: Math.floor((thresholds.reflect * limit) / 2),
		};
	};
	if (!canReflect || hasFailed("reflection")) {
		return plan({ background, waitFor });
	}
	if (memoryTokens >= thresholds.reflect * limit) {
		const ready = reflections.find((record) => record.status === "ready");
		const claimed = reflections.find((record) => record.status === "claimed");
		if (ready) commit({ type: "activated", id: ready.id, at: now });
		else if (claimed) waitFor.push(claimed.id);
		else return plan({ foreground: [reflectJob()], background, waitFor });
	} else if (
		memoryTokens >= thresholds.reflectEarly * limit &&
		reflections.length === 0
	) {
		background.push(reflectJob());
	}
	return plan({ background, waitFor });
}

/**
 * The oldest run of compactable parts that no record holds, in conversation
 * order. The run stops at the first part that is held or may not be
 * compacted, such as the latest user message, so each record renders where
 * its parts were and no part between them moves.
 */
function unobservedRun({
	messages,
	analysis,
	state,
}: {
	messages: IdentifiableMessage[];
	analysis: MessageAnalysis;
	state: MemoryState;
}): IdentifiablePart[] {
	const held = heldPartIds(state);
	const run: IdentifiablePart[] = [];
	for (const message of messages) {
		for (const part of message.parts) {
			if (!held.has(part.id) && analysis.compactable.has(part.id)) {
				run.push(part);
			} else if (run.length > 0) {
				return run;
			}
		}
	}
	return run;
}

/**
 * Parts to cut in this request only, so that it fits in `limit`, with the
 * characters of each to keep (0 for a placeholder). First the oldest parts
 * become placeholders, except the latest user message and the last message.
 * Then the largest parts that are left, those two included, are cut to their
 * start. The request is over `limit` only when the instructions and tools
 * alone are.
 */
export function fitToLimit({
	messages,
	state,
	limit,
	measure,
}: {
	messages: IdentifiableMessage[];
	state: MemoryState;
	limit: number;
	measure: Measure;
}): Map<string, number> {
	const cuts = new Map<string, number>();
	const size = () =>
		measure.request(renderConversation({ messages, state, cuts }).messages);
	let current = size();
	if (current <= limit) return cuts;
	const covered = coveredPartIds(state);
	const pruned = new Set(state.pruned);
	const lastUser = messages.findLastIndex(
		(message) => message.raw.role === "user",
	);
	const candidates = messages.flatMap((message, messageIndex) =>
		message.raw.role === "system"
			? []
			: message.parts
					.filter((part) => !covered.has(part.id) && !pruned.has(part.id))
					.map((part) => ({ part, messageIndex })),
	);

	for (const { part, messageIndex } of candidates) {
		if (messageIndex === lastUser || messageIndex === messages.length - 1) {
			continue;
		}
		const savings = measure.part(part, false) - measure.part(part, true);
		if (savings <= 0) continue;
		cuts.set(part.id, 0);
		current -= savings;
		if (current <= limit) {
			current = size();
			if (current <= limit) return cuts;
		}
	}

	/* Tokens left in each part, estimated from the share of characters kept. */
	const remaining = new Map(
		candidates
			.filter(({ part }) => !cuts.has(part.id))
			.map(({ part }) => [
				part.id,
				{
					part,
					tokens: measure.part(part, false),
					characters: contentOf(part).length,
				},
			]),
	);
	for (let attempt = 0; attempt < 20 && current > limit; attempt++) {
		const largest = [...remaining.values()].reduce<
			{ part: IdentifiablePart; tokens: number; characters: number } | undefined
		>(
			(most, entry) => (!most || entry.tokens > most.tokens ? entry : most),
			undefined,
		);
		if (!largest || largest.tokens <= 0) break;
		const share = Math.max(
			0,
			(largest.tokens - (current - limit) - 200) / largest.tokens,
		);
		const characters = Math.floor(largest.characters * share);
		cuts.set(largest.part.id, characters);
		remaining.set(largest.part.id, {
			...largest,
			tokens: Math.floor(largest.tokens * share),
			characters,
		});
		current = size();
	}
	return cuts;
}

/** Records in conversation order, by the position of their first part. Records with no part in the conversation come last. */
function orderRecords(
	records: MemoryRecord[],
	messages: IdentifiableMessage[],
): MemoryRecord[] {
	const position = new Map<string, number>();
	let index = 0;
	for (const message of messages) {
		for (const part of message.parts) position.set(part.id, index++);
	}
	const first = new Map(
		records.map((record) => [
			record.id,
			record.partIds.reduce(
				(lowest, id) => Math.min(lowest, position.get(id) ?? lowest),
				Number.MAX_VALUE,
			),
		]),
	);
	return records.toSorted((a, b) => first.get(a.id)! - first.get(b.id)!);
}

function partsOlderThanKeepRecent({
	messages,
	policy,
	measure,
}: {
	messages: IdentifiableMessage[];
	policy: PlanPolicy;
	measure: Measure;
}): PartContext[] {
	const raw = messages.map((message) => message.raw);
	const tokensAfter = tokensAfterParts(messages, (part) =>
		measure.part(part, false),
	);
	const lastUser = messages.findLastIndex(
		(message) => message.raw.role === "user",
	);
	return messages.flatMap((message, messageIndex) =>
		message.raw.role === "system" || messageIndex === lastUser
			? []
			: message.parts.flatMap((part, partIndex) =>
					partIsOlderThan({
						messages: raw,
						messageIndex,
						partIndex,
						ageLimit: policy.keepRecent,
						tokensAfter,
					})
						? [
								{
									messages: raw,
									message: message.raw,
									messageIndex,
									part,
									partIndex,
								},
							]
						: [],
				),
	);
}

/** The IDs of the parts, without a tool call whose result is missing or a result whose call is missing. */
function pairToolParts(candidates: PartContext[]): string[] {
	const ids = (type: "tool-call" | "tool-result") =>
		new Set(
			candidates.flatMap(({ part }) =>
				part.type === type ? [part.toolCallId] : [],
			),
		);
	const calls = ids("tool-call");
	const results = ids("tool-result");
	return candidates
		.filter(({ part }) => {
			if (part.type === "tool-call") return results.has(part.toolCallId);
			if (part.type === "tool-result") return calls.has(part.toolCallId);
			return true;
		})
		.map(({ part }) => part.id);
}

/** The parts as a transcript, grouped by message, with the time each message was sent when it is known. */
export function serializeParts({
	messages,
	partIds,
	getMessageDate,
	pruned = new Set(),
}: {
	messages: IdentifiableMessage[];
	partIds: string[];
	getMessageDate?: (message: ModelMessage) => Date | undefined;
	/** Parts to show by name only. */
	pruned?: Set<string>;
}): string {
	/* A pruned part shows only what it was, so the observer does not read it again. */
	const serialize = (part: IdentifiablePart) => {
		if (part.type === "text" && !pruned.has(part.id)) return part.text;
		const name =
			part.type === "tool-call" || part.type === "tool-result"
				? ` name="${part.toolName}"`
				: "";
		return pruned.has(part.id)
			? `<${part.type}${name} pruned="true" />`
			: `<${part.type}${name}>${contentOf(part)}</${part.type}>`;
	};
	const wanted = new Set(partIds);
	return messages
		.flatMap((message) => {
			const parts = message.parts.filter((part) => wanted.has(part.id));
			if (parts.length === 0) return [];
			const sentAt = getMessageDate?.(message.raw);
			const attributes = sentAt
				? ` sentAt="${formatTimestamp(sentAt.getTime())}"`
				: "";
			return [
				`<${message.raw.role}${attributes}>\n${parts.map(serialize).join("\n")}\n</${message.raw.role}>`,
			];
		})
		.join("\n");
}
