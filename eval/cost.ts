/**
 * Replays each synthetic conversation one agent step at a time and compares
 * what each strategy sends: the full conversation, Prunella 0.3.0 with its
 * rolling summary (set up like Otto), and this version. Usage:
 * `bun eval/cost.ts [limit] [case,case]`.
 *
 * Cost is in units of one uncached input token of the agent's model. A cache
 * read costs `CACHE_READ`, a cache write `CACHE_WRITE`, and an output token
 * `OUTPUT`. The memory model costs `MEMORY_PRICE` of the agent's model. The
 * prompt cache is ideal: each step reads the longest prefix that matches
 * the step before, and writes the rest. The agent's own output is the same
 * for every strategy, so it is left out.
 */
import { type LanguageModel, type ModelMessage, wrapLanguageModel } from "ai";
import { Prunella as LegacyPrunella } from "prunella-legacy";
import { Prunella } from "../src/index";
import { createInMemoryStorage } from "../src/test-utils";
import type { EvalCase } from "./cases";
import { bedrockModel, estimator, limit, selectedCases } from "./setup";

const CACHE_READ = 0.1;
const CACHE_WRITE = 1.25;
const OUTPUT = 5;
const MEMORY_PRICE = Number(process.env.MEMORY_PRICE ?? 1);

const INSTRUCTIONS =
	"You are an operations assistant. Use tools to answer. Quote exact values.";

type Usage = { input: number; output: number; calls: number };
function meteredModel(usage: Usage): LanguageModel {
	return wrapLanguageModel({
		model: bedrockModel,
		middleware: {
			specificationVersion: "v4",
			wrapGenerate: async ({ doGenerate }) => {
				const result = await doGenerate();
				usage.calls++;
				usage.input += result.usage.inputTokens.total ?? 0;
				usage.output += result.usage.outputTokens.total ?? 0;
				return result;
			},
		},
	});
}

function requestTokens(messages: ModelMessage[]): number {
	return estimator.count({
		messages: [{ role: "system", content: INSTRUCTIONS }, ...messages],
	});
}

type Totals = {
	input: number;
	read: number;
	write: number;
	peak: number;
	over: number;
};
const emptyTotals = (): Totals => ({
	input: 0,
	read: 0,
	write: 0,
	peak: 0,
	over: 0,
});

/** Adds one step, priced against the step before it with an ideal prompt cache. */
function addStep(
	totals: Totals,
	previous: ModelMessage[] | undefined,
	current: ModelMessage[],
) {
	let shared = 0;
	while (
		previous &&
		shared < previous.length &&
		shared < current.length &&
		JSON.stringify(previous[shared]) === JSON.stringify(current[shared])
	) {
		shared++;
	}
	const total = requestTokens(current);
	const read = previous ? requestTokens(current.slice(0, shared)) : 0;
	totals.input += total;
	totals.read += read;
	totals.write += total - read;
	totals.peak = Math.max(totals.peak, total);
	if (total > limit) totals.over++;
}

const cachedCost = (totals: Totals) =>
	totals.read * CACHE_READ + totals.write * CACHE_WRITE;
const memoryCost = (usage: Usage) =>
	(usage.input + usage.output * OUTPUT) * MEMORY_PRICE;

type Summary = {
	id: string;
	sessionId: string;
	spans: unknown[];
	text: string;
};
function legacyStore() {
	const summaries = new Map<string, Summary>();
	return {
		createSummary: async ({ summary }: { summary: Summary }) => {
			summaries.set(summary.id, summary);
		},
		getSummary: async ({ id }: { id: string }) => summaries.get(id)!,
		getSummariesForSession: async ({ sessionId }: { sessionId: string }) =>
			[...summaries.values()].filter((s) => s.sessionId === sessionId),
		updateSummary: async ({ summary }: { summary: Summary }) => {
			summaries.set(summary.id, summary);
		},
		deleteSummary: async ({ id }: { id: string }) => {
			summaries.delete(id);
		},
	};
}

/** Prunella 0.3.0 with Otto's policy, with its budget at `limit`. */
function createLegacy(model: LanguageModel) {
	const maxInputTokens = limit / 0.8;
	const prunella = new LegacyPrunella({
		estimator,
		pruningPolicy: {
			AND: [
				{ OR: [{ hasType: "tool-call" }, { hasType: "tool-result" }] },
				{ olderThan: { messages: 1 } },
				{
					shouldPrune: ({ part }) =>
						estimator.count({
							messages: [{ role: "user", content: JSON.stringify(part) }],
						}) >= 400,
				},
				{
					OR: [{ olderThan: { turns: 6 } }, { hasPressure: { budget: limit } }],
				},
			],
		},
		compaction: {
			enabled: true,
			store: legacyStore() as never,
			model,
			policy: {
				compactionThreshold: limit,
				keepRecent: { tokens: Math.round(limit * 0.25) },
				canCompact: ({ messages, messageIndex }) =>
					messageIndex < messages.length - 2,
				minCompactableSpan: Math.round(maxInputTokens * 0.015),
			},
		},
	});
	return async (messages: ModelMessage[], sessionId: string) =>
		(
			await prunella.prepare({
				messages,
				instructions: INSTRUCTIONS,
				sessionId,
				config: undefined,
			})
		).messages;
}

function createCurrent(model: LanguageModel, evalCase: EvalCase) {
	const running: Promise<void>[] = [];
	const prunella = new Prunella({
		estimator,
		storage: createInMemoryStorage(),
		model,
		limit,
		getMessageDate: (message) => evalCase.sentAt.get(message),
		waitUntil: (promise) => running.push(promise),
	});
	return async (messages: ModelMessage[], sessionId: string) => {
		const result = await prunella.prepare({
			messages,
			instructions: INSTRUCTIONS,
			sessionId,
			config: undefined,
		});
		await Promise.all(running.splice(0));
		return result.messages;
	};
}

const strategies = ["full", "legacy", "current"] as const;
type Strategy = (typeof strategies)[number];
const grand = Object.fromEntries(
	strategies.map((name) => [
		name,
		{ totals: emptyTotals(), usage: { input: 0, output: 0, calls: 0 } },
	]),
) as Record<Strategy, { totals: Totals; usage: Usage }>;

const lines: string[] = [];
const row = (cells: (string | number)[]) => `| ${cells.join(" | ")} |`;
lines.push(
	row([
		"case",
		"strategy",
		"steps",
		"input",
		"peak",
		"steps over limit",
		"cache hit",
		"memory calls",
		"cost, no cache",
		"cost, ideal cache",
	]),
);
lines.push(row(Array(10).fill("---")));

for (const evalCase of selectedCases) {
	const usage: Record<Strategy, Usage> = {
		full: { input: 0, output: 0, calls: 0 },
		legacy: { input: 0, output: 0, calls: 0 },
		current: { input: 0, output: 0, calls: 0 },
	};
	const prepare: Record<
		Strategy,
		(messages: ModelMessage[], sessionId: string) => Promise<ModelMessage[]>
	> = {
		full: async (messages) => messages,
		legacy: createLegacy(meteredModel(usage.legacy)),
		current: createCurrent(meteredModel(usage.current), evalCase),
	};
	const totals = {
		full: emptyTotals(),
		legacy: emptyTotals(),
		current: emptyTotals(),
	};
	const previous: Partial<Record<Strategy, ModelMessage[]>> = {};
	let steps = 0;
	for (let end = 1; end <= evalCase.messages.length; end++) {
		if (evalCase.messages[end]?.role !== "assistant") continue;
		steps++;
		const prefix = evalCase.messages.slice(0, end);
		for (const name of strategies) {
			const rendered = await prepare[name](prefix, evalCase.name);
			addStep(totals[name], previous[name], rendered);
			previous[name] = rendered;
		}
	}
	for (const name of strategies) {
		const t = totals[name];
		const u = usage[name];
		lines.push(
			row([
				evalCase.name,
				name,
				steps,
				t.input,
				t.peak,
				t.over,
				`${Math.round((t.read / t.input) * 100)}%`,
				u.calls,
				Math.round(t.input + memoryCost(u)),
				Math.round(cachedCost(t) + memoryCost(u)),
			]),
		);
		for (const key of ["input", "read", "write", "over"] as const) {
			grand[name].totals[key] += t[key];
		}
		grand[name].totals.peak = Math.max(grand[name].totals.peak, t.peak);
		grand[name].usage.input += u.input;
		grand[name].usage.output += u.output;
		grand[name].usage.calls += u.calls;
	}
}

console.log(`limit ${limit}, memory price ${MEMORY_PRICE}\n`);
console.log(lines.join("\n"));
console.log("\nAll cases:");
for (const name of strategies) {
	const { totals, usage } = grand[name];
	console.log(
		`${name}: input ${totals.input}, steps over limit ${totals.over}, cache hit ${Math.round((totals.read / totals.input) * 100)}%, memory calls ${usage.calls}, cost no cache ${Math.round(totals.input + memoryCost(usage))}, cost ideal cache ${Math.round(cachedCost(totals) + memoryCost(usage))} (agent ${Math.round(cachedCost(totals))} + memory ${Math.round(memoryCost(usage))})`,
	);
}
