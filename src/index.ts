import type { UsageEstimator } from "@tokenxl/count";
import {
	type LanguageModel,
	type ModelMessage,
	type ToolSet,
	jsonSchema,
	tool,
} from "ai";
import type { PartAge } from "./age";
import {
	type MemoryEvent,
	type MemoryState,
	applyMemoryEvents,
	createMemoryState,
} from "./memory";
import {
	type Measure,
	type MemoryJob,
	type PartContext,
	type PlanPolicy,
	type Thresholds,
	analyzeMessages,
	claimFor,
	fitToLimit,
	planMemory,
	serializeParts,
} from "./plan";
import {
	RECALL_TOOL_NAME,
	addDateLines,
	contentOf,
	measureParts,
	renderConversation,
} from "./render";
import type { RuntimeConfig } from "./runtime-config";
import {
	type IdentifiableMessage,
	attachIdsToMessages,
	partsOf,
} from "./utils";
import {
	type MemoryWriter,
	countTextTokens,
	createMemoryWriter,
} from "./writer";

export type { PartAge } from "./age";
export type { MemoryEvent, MemoryRecord, MemoryState } from "./memory";
export type {
	MemoryJob,
	ObserveJob,
	PartContext,
	ReflectJob,
	Thresholds,
} from "./plan";
export type { RuntimeConfig } from "./runtime-config";
export type { MemoryWriter, ObserveInput, ReflectInput } from "./writer";
export { applyMemoryEvent, createMemoryState } from "./memory";
export { createMemoryWriter } from "./writer";

/**
 * The part IDs that `prepare` gives `messages`, by message and part index, so
 * a host can find the part that an ID in a `MemoryState` names. String content
 * is one part. Pass the `getMessageDate` that the Prunella instance has.
 */
export function identifyParts(
	messages: ModelMessage[],
	options?: { getMessageDate?: (message: ModelMessage) => Date | undefined },
): string[][] {
	const getMessageDate = options?.getMessageDate;
	const dated = getMessageDate
		? addDateLines(messages, getMessageDate)
		: messages;
	return attachIdsToMessages(dated).map((message, i) => {
		const ids = message.parts.map((part) => part.id);
		/* A date line is a new first part, which `messages` does not have. */
		return ids.slice(ids.length - partsOf(messages[i]!).length);
	});
}

/** Saves one `MemoryState` for each session, with a version for compare-and-set. */
export type MemoryStorage<TConfig extends RuntimeConfig = undefined> = {
	load: (args: {
		sessionId: string;
		config: TConfig;
	}) => Promise<{ state: MemoryState; version: number } | undefined>;
	/**
	 * Save `state` only when the stored version is `expectedVersion`, or when
	 * nothing is stored and `expectedVersion` is `undefined`. Return false
	 * when another write came first.
	 */
	save: (args: {
		sessionId: string;
		config: TConfig;
		state: MemoryState;
		expectedVersion: number | undefined;
	}) => Promise<boolean>;
};

export type JobPhase = "started" | "finished" | "failed" | "skipped";

export type PrunellaHooks<TConfig extends RuntimeConfig = undefined> = {
	/**
	 * Fires as each job runs. `background` is true for a job that the turn does
	 * not wait for, so a host can show that memory work is in progress.
	 */
	onJob?: (args: {
		phase: JobPhase;
		job: MemoryJob;
		background: boolean;
		sessionId: string;
		config: TConfig;
		error?: unknown;
	}) => void | Promise<void>;
};

const DEFAULT_THRESHOLDS: Thresholds = {
	prune: { at: 0.75, to: 0.5 },
	observe: 0.85,
	observeEarly: 0.6,
	observeEvery: 0.1,
	reflect: 0.2,
	reflectEarly: 0.12,
};

const MAX_RECALLABLE = 10_000;
const MAX_COMMIT_ATTEMPTS = 5;
const MAX_ROUNDS = 4;

/** The definition of `recall`, without `execute`. Token counts use it. */
const recallToolDefinition = tool({
	description:
		"Read the original content of a pruned or cut part, or the original messages of an observations or reflection record. Long content comes in pages.",
	inputSchema: jsonSchema<RecallInput>({
		type: "object",
		properties: {
			id: {
				type: "string",
				description: "The id of the part or the record.",
			},
			offset: {
				type: "number",
				description: "The first character to read. Defaults to 0.",
			},
		},
		required: ["id"],
	}),
});

type RecallInput = { id: string; offset?: number };

/** A page of `recall` that ends after `pageCharacters`, with where to read next. */
function pageOf(
	content: string,
	offset: number,
	pageCharacters: number,
): string {
	const end = Math.min(content.length, offset + pageCharacters);
	const page = content.slice(offset, end);
	if (offset === 0 && end === content.length) return page;
	const next =
		end < content.length ? ` Call again with offset ${end} for more.` : "";
	return `${page}\n[Characters ${offset} to ${end} of ${content.length}.${next}]`;
}

export class Prunella<TConfig extends RuntimeConfig = undefined> {
	private estimator: UsageEstimator;
	private storage: MemoryStorage<TConfig>;
	private writer: MemoryWriter;
	private policy: PlanPolicy;
	private hooks: PrunellaHooks<TConfig> | undefined;
	private schedule: (job: MemoryJob, config: TConfig) => void;
	private now: () => number;
	private getMessageDate:
		| ((message: ModelMessage) => Date | undefined)
		| undefined;
	private writerInstructions: string | undefined;
	/** Jobs of this instance, by record ID, while they run. */
	private running = new Map<string, Promise<void>>();
	/** Content for `recall`, by part or record ID, oldest first. */
	private recallable = new Map<string, () => string>();

	/** `recall`. Send it with every request; token counts include it. */
	public readonly tools = {
		[RECALL_TOOL_NAME]: tool({
			...recallToolDefinition,
			execute: ({ id, offset }: RecallInput) => {
				const content = this.recallable.get(id)?.();
				return content === undefined
					? "Nothing to recall with this id."
					: pageOf(
							content,
							offset ?? 0,
							/* About a quarter of the limit, at about four characters a token. */
							Math.max(2000, this.policy.limit),
						);
			},
		}),
	};

	constructor(args: {
		/**
		 * Counts tokens, for example `createUsageEstimator("anthropic/claude-sonnet-5.5")`
		 * from `@tokenxl/count`. Use a profile for the model that gets the messages.
		 */
		estimator: UsageEstimator;
		storage: MemoryStorage<TConfig>;
		/** The model that writes observations and reflections. */
		model?: LanguageModel;
		/** Replaces the default observer and reflector, which use `model`. */
		writer?: MemoryWriter;
		/** Tokens of the whole request: instructions, tools, and messages. */
		limit: number;
		thresholds?: Partial<Thresholds>;
		/** Parts this recent are never pruned or compacted. Defaults to the latest 20% of `limit`. */
		keepRecent?: PartAge;
		/** Parts that may be observed. Defaults to every part. */
		canCompact?: (context: PartContext) => boolean;
		/** Parts that may be pruned. Defaults to tool results. */
		canPrune?: (context: PartContext) => boolean;
		minPruneTokens?: number;
		minObserveTokens?: number;
		leaseMs?: number;
		retryAfterMs?: number;
		/** Added to the observer and reflector prompts. */
		instructions?: string;
		/**
		 * The time a message was sent. Observations are dated with it, and a user
		 * message on a new day starts with a date line.
		 */
		getMessageDate?: (message: ModelMessage) => Date | undefined;
		/**
		 * Runs a background job. A host with a job queue sends the job to it and
		 * calls `runJob` in the worker. Defaults to running it in this process.
		 */
		schedule?: (job: MemoryJob, config: TConfig) => void;
		/** Gets each job that the default `schedule` runs in this process. */
		waitUntil?: (promise: Promise<void>) => void;
		hooks?: PrunellaHooks<TConfig>;
		now?: () => number;
	}) {
		if (!args.writer && !args.model) {
			throw new Error("Prunella needs a model or a writer");
		}
		this.estimator = args.estimator;
		this.storage = args.storage;
		this.writer =
			args.writer ??
			createMemoryWriter({ model: args.model!, estimator: args.estimator });
		this.policy = {
			limit: args.limit,
			thresholds: { ...DEFAULT_THRESHOLDS, ...args.thresholds },
			keepRecent: args.keepRecent ?? { tokens: Math.round(args.limit * 0.2) },
			canCompact: args.canCompact ?? (() => true),
			canPrune: args.canPrune ?? (({ part }) => part.type === "tool-result"),
			minPruneTokens: args.minPruneTokens ?? 200,
			minObserveTokens: args.minObserveTokens ?? 1000,
			leaseMs: args.leaseMs ?? 10 * 60_000,
			retryAfterMs: args.retryAfterMs ?? 5 * 60_000,
		};
		this.hooks = args.hooks;
		this.now = args.now ?? Date.now;
		this.getMessageDate = args.getMessageDate;
		this.writerInstructions = args.instructions;
		this.schedule =
			args.schedule ??
			((job, config) => {
				const run = this.runJob(job, config).catch(() => undefined);
				args.waitUntil?.(run);
			});
	}

	/**
	 * Prepare messages for one request. In `write` mode it commits pruning and
	 * activations, runs the jobs that the request needs, and schedules the
	 * others. In `read` mode it only renders.
	 */
	public async prepare({
		messages,
		tools,
		instructions,
		sessionId,
		config,
		mode = "write",
	}: {
		messages: ModelMessage[];
		/** The tools sent with the messages. Prunella only counts them. */
		tools?: ToolSet;
		/** The instructions sent with the messages. Prunella only counts them. */
		instructions?: string;
		sessionId: string;
		config: TConfig;
		mode?: "write" | "read";
	}): Promise<{
		messages: ModelMessage[];
		/** The index after the memory messages: a good place for a cache point. */
		memoryEnd: number | undefined;
	}> {
		const dated = this.getMessageDate
			? addDateLines(messages, this.getMessageDate)
			: messages;
		/* A dated message is a new object, so dates are looked up by position. */
		const sentAt = new Map(
			dated.map((message, i) => [message, this.getMessageDate?.(messages[i]!)]),
		);
		const getMessageDate = (message: ModelMessage) => sentAt.get(message);
		const identified = attachIdsToMessages(dated);
		const requestTools = { ...tools, [RECALL_TOOL_NAME]: recallToolDefinition };
		const measure: Measure = {
			request: (rendered) =>
				this.estimator.count({
					messages:
						instructions === undefined
							? rendered
							: [{ role: "system", content: instructions }, ...rendered],
					tools: requestTools,
				}),
			text: (text) => countTextTokens(this.estimator, text),
			part: measureParts(this.estimator, identified),
		};

		let state =
			(await this.storage.load({ sessionId, config }))?.state ??
			createMemoryState();
		if (mode === "write") {
			const analysis = analyzeMessages({
				messages: identified,
				policy: this.policy,
				measure,
			});
			for (let round = 0; round < MAX_ROUNDS; round++) {
				const plan = planMemory({
					sessionId,
					messages: identified,
					analysis,
					state,
					policy: this.policy,
					measure,
					now: this.now(),
					getMessageDate,
				});
				state =
					plan.events.length > 0
						? (await this.commit({ sessionId, config, events: plan.events }))
								.state
						: plan.state;
				/* A job of this instance leaves `running` when it ends, so it is waited for once. */
				const waits = plan.waitFor.flatMap((id) => this.running.get(id) ?? []);
				if (plan.foreground.length === 0 && waits.length === 0) {
					for (const job of plan.background) this.schedule(job, config);
					break;
				}
				if (waits.length > 0) {
					await Promise.all(waits);
				} else {
					for (const job of plan.foreground) {
						await this.execute({ job, config, background: false });
					}
				}
				state =
					(await this.storage.load({ sessionId, config }))?.state ?? state;
			}
		}

		const cuts = fitToLimit({
			messages: identified,
			state,
			limit: this.policy.limit,
			measure,
		});
		const rendered = renderConversation({
			messages: identified,
			state,
			cuts,
		});
		this.rememberForRecall({ identified, state, cuts, getMessageDate });
		return rendered;
	}

	/** Run a job: claim its record, write it, and save the result. A job that another run claimed is skipped. */
	public async runJob(job: MemoryJob, config: TConfig): Promise<void> {
		await this.execute({ job, config, background: true });
	}

	private async execute({
		job,
		config,
		background,
	}: {
		job: MemoryJob;
		config: TConfig;
		background: boolean;
	}): Promise<void> {
		const { sessionId } = job;
		const notify = (phase: JobPhase, error?: unknown) =>
			this.hooks?.onJob?.({
				phase,
				job,
				background,
				sessionId,
				config,
				error,
			});
		const { accepted } = await this.commit({
			sessionId,
			config,
			events: [claimFor(job, this.now())],
		});
		if (!accepted[0]) {
			await notify("skipped");
			return;
		}
		const run = (async () => {
			await notify("started");
			try {
				const written: { text: string; currentTask?: string } =
					job.type === "observe"
						? await this.writer.observe({
								transcript: job.transcript,
								priorObservations: job.priorObservations,
								observedAt: job.observedAt,
								instructions: this.writerInstructions,
							})
						: await this.writer.reflect({
								observations: job.observations,
								currentTask: job.currentTask,
								targetTokens: job.targetTokens,
								instructions: this.writerInstructions,
							});
				await this.commit({
					sessionId,
					config,
					events: [
						{
							type: "written",
							id: job.recordId,
							text: written.text,
							currentTask:
								job.type === "reflect" ? job.currentTask : written.currentTask,
							at: this.now(),
						},
					],
				});
				await notify("finished");
			} catch (error) {
				await this.commit({
					sessionId,
					config,
					events: [{ type: "failed", id: job.recordId, at: this.now() }],
				});
				await notify("failed", error);
			}
		})().finally(() => this.running.delete(job.recordId));
		this.running.set(job.recordId, run);
		await run;
	}

	/** Load, apply, and save with compare-and-set. On a conflict, start again from the stored state. */
	private async commit({
		sessionId,
		config,
		events,
	}: {
		sessionId: string;
		config: TConfig;
		events: MemoryEvent[];
	}): Promise<ReturnType<typeof applyMemoryEvents>> {
		for (let attempt = 0; attempt < MAX_COMMIT_ATTEMPTS; attempt++) {
			const stored = await this.storage.load({ sessionId, config });
			const result = applyMemoryEvents(
				stored?.state ?? createMemoryState(),
				events,
			);
			if (!result.accepted.some(Boolean)) return result;
			if (
				await this.storage.save({
					sessionId,
					config,
					state: result.state,
					expectedVersion: stored?.version,
				})
			) {
				return result;
			}
		}
		throw new Error(
			`Could not save memory for session ${sessionId} after ${MAX_COMMIT_ATTEMPTS} attempts`,
		);
	}

	/**
	 * Registers content for `recall`. Part IDs come from content and records do
	 * not change, so only new IDs are added, and each keeps only the parts it
	 * needs.
	 */
	private rememberForRecall({
		identified,
		state,
		cuts,
		getMessageDate,
	}: {
		identified: IdentifiableMessage[];
		state: MemoryState;
		cuts: Map<string, number>;
		getMessageDate: (message: ModelMessage) => Date | undefined;
	}) {
		const partIds = [...state.pruned, ...cuts.keys()].filter(
			(id) => !this.recallable.has(id),
		);
		const records = state.records.filter(
			(record) => record.status === "active" && !this.recallable.has(record.id),
		);
		if (partIds.length === 0 && records.length === 0) return;
		const parts = new Map(
			identified.flatMap((message) =>
				message.parts.map((part) => [part.id, part] as const),
			),
		);
		for (const id of partIds) {
			const part = parts.get(id);
			if (part) this.recallable.set(id, () => contentOf(part));
		}
		for (const record of records) {
			const covered = new Set(record.partIds);
			const recordMessages = identified.filter((message) =>
				message.parts.some((part) => covered.has(part.id)),
			);
			this.recallable.set(record.id, () =>
				serializeParts({
					messages: recordMessages,
					partIds: record.partIds,
					getMessageDate,
				}),
			);
		}
		for (const id of this.recallable.keys()) {
			if (this.recallable.size <= MAX_RECALLABLE) break;
			this.recallable.delete(id);
		}
	}
}
