import type { UsageEstimator } from "@tokenxl/count";
import { type LanguageModel, Output, generateText, jsonSchema } from "ai";
import dedent from "dedent";

export type ObserveInput = {
	/** The messages to observe, as text. */
	transcript: string;
	/** The active records before the transcript, oldest first. Context only. */
	priorObservations: string[];
	/** Epoch milliseconds of the observation. */
	observedAt: number;
	instructions?: string;
};

export type ReflectInput = {
	/** The records to rewrite, oldest first. */
	observations: string[];
	currentTask?: string;
	/** The reflection should be at most this many tokens. */
	targetTokens: number;
	instructions?: string;
};

/** Writes memory records. Replace it to use other prompts or models. */
export type MemoryWriter = {
	observe: (input: ObserveInput) => Promise<{
		text: string;
		/** `undefined` when no task is open. */
		currentTask?: string;
	}>;
	reflect: (input: ReflectInput) => Promise<{ text: string }>;
};

const OBSERVER_SYSTEM = dedent`
	You are the observer in the memory system of an AI agent. You read part of the agent's conversation that is about to leave its context window, and you write observations that replace it. The agent sees only your observations, not the original messages. Anything you leave out is lost, so when you are not sure, keep it.
`;

const REFLECTOR_SYSTEM = dedent`
	You are the reflector in the memory system of an AI agent. Your output replaces all of the agent's observations, so anything you leave out is lost.
`;

const OBSERVATION_RULES = dedent`
	- Write one observation per line, oldest first. Start each line with a priority mark: 🔴 important (goals, constraints, decisions, facts the user stated, results that later work depends on), 🟡 useful, 🟢 minor, ✅ done.
	- Keep what the user stated apart from what the user asked: "User stated ..." and "User asked ...". Keep the user's own words for preferences and constraints.
	- For a tool call, record what was looked up or changed, and the key results.
	- Copy exact values: names, IDs, numbers, dates, paths, URLs, queries, and error messages. Never round or shorten them.
	- When a value changes, write the new value and the old one: "X is now Y (was Z)".
	- Record what the assistant answered or concluded, and what is still open.
	- Put the steps of one task under one line, indented with "  - ".
	- Group observations by date. Start with a date line, "Date: YYYY-MM-DD", and add one each time the date changes. Start a line with the time, "HH:MM", when it is known.
	- Write every date as an absolute date. Change a relative date to an absolute date from the date of its message: "User stated the release is on 2026-12-07 ("next Monday")".
	- Use simple English and a telegraphic style.
`;

/** Guidance for each reflector attempt, more forceful after an output that was too long. */
const COMPRESSION_GUIDANCE = [
	"Aim for about half of the original length.",
	"Your last output was too long. Aim for a third of the original length. Collapse each finished task into one line.",
	"Your last outputs were too long. Aim for a quarter of the original length. Keep only 🔴 lines, open work, and the exact values that open work needs.",
];

/** UTC, to the minute: "2026-12-04 14:30 UTC". */
export function formatTimestamp(epochMs: number): string {
	return `${new Date(epochMs).toISOString().slice(0, 16).replace("T", " ")} UTC`;
}

export function countTextTokens(
	estimator: UsageEstimator,
	text: string,
): number {
	return estimator.count({ messages: [{ role: "user", content: text }] });
}

function additionalInstructions(instructions: string | undefined): string {
	return instructions ? `Additional instructions: ${instructions}` : "";
}

/**
 * The default writer: one model call for an observation, and up to
 * `reflectionAttempts` calls for a reflection. A reflection keeps the first
 * output within `targetTokens`, or else the smallest output that is smaller
 * than its input. It throws when no output is smaller than its input.
 */
export function createMemoryWriter({
	model,
	estimator,
	reflectionAttempts = 3,
}: {
	model: LanguageModel;
	estimator: UsageEstimator;
	reflectionAttempts?: number;
}): MemoryWriter {
	if (!(reflectionAttempts >= 1)) {
		throw new Error("reflectionAttempts must be at least 1");
	}
	return {
		observe: async ({
			transcript,
			priorObservations,
			observedAt,
			instructions,
		}) => {
			const prior =
				priorObservations.length > 0
					? `<PriorObservations>\n${priorObservations.join("\n")}\n</PriorObservations>\n\n`
					: "";
			const result = await generateText({
				model,
				instructions: OBSERVER_SYSTEM,
				prompt: dedent`
					${prior}<Transcript observedAt="${formatTimestamp(observedAt)}">
					${transcript}
					</Transcript>

					Write observations about the <Transcript>.${prior ? " The <PriorObservations> come before it and are kept. Do not repeat them." : ""} A message's "sentAt" is the time it was sent. For a message with no "sentAt", use "observedAt". A part marked pruned="true" was too large to keep, and its content is not shown. Do not guess it; the replies after it tell what it held.
					${OBSERVATION_RULES}

					In currentTask, write what the agent is working on at the end of the transcript and its next step, in one to three lines. Write "None" when no task is open.

					${additionalInstructions(instructions)}
				`,
				output: Output.object({
					schema: jsonSchema<{ observations: string; currentTask: string }>({
						type: "object",
						properties: {
							observations: { type: "string" },
							currentTask: { type: "string" },
						},
						required: ["observations", "currentTask"],
					}),
				}),
			});
			const { observations, currentTask } = result.output;
			const task = currentTask.trim();
			const open =
				task.length > 0 && task.toLowerCase().replace(/\.$/, "") !== "none";
			return {
				text: observations,
				currentTask: open ? currentTask : undefined,
			};
		},
		reflect: async ({
			observations,
			currentTask,
			targetTokens,
			instructions,
		}) => {
			const input = observations.join("\n");
			const inputTokens = countTextTokens(estimator, input);
			let smallest: { text: string; tokens: number } | undefined;
			for (let attempt = 0; attempt < reflectionAttempts; attempt++) {
				const guidance =
					COMPRESSION_GUIDANCE[
						Math.min(attempt, COMPRESSION_GUIDANCE.length - 1)
					];
				const result = await generateText({
					model,
					instructions: REFLECTOR_SYSTEM,
					prompt: dedent`
						<Observations>
						${input}
						</Observations>
						${currentTask ? `\n<CurrentTask>\n${currentTask}\n</CurrentTask>\n` : ""}
						Rewrite the <Observations> into one shorter list that replaces them.
						- Keep every 🔴 fact, and every exact value: names, IDs, numbers, dates, paths, decisions, and constraints.
						- Merge duplicates. Where a later observation replaces an earlier one, keep only the latest state, with the old value in parentheses when it may matter.
						- Mark finished work as done, and collapse its steps.
						- Keep everything that the current task needs.
						- When you must cut, drop 🟢 lines first, then 🟡 lines.
						- Keep each line under its date. Keep times only where the order of events or a deadline needs them.
						${OBSERVATION_RULES}
						- ${guidance}

						${additionalInstructions(instructions)}
					`,
					output: Output.object({
						schema: jsonSchema<{ observations: string }>({
							type: "object",
							properties: { observations: { type: "string" } },
							required: ["observations"],
						}),
					}),
				});
				const text = result.output.observations;
				const tokens = countTextTokens(estimator, text);
				if (tokens < inputTokens && tokens <= targetTokens) return { text };
				if (tokens < inputTokens && (!smallest || tokens < smallest.tokens)) {
					smallest = { text, tokens };
				}
			}
			if (smallest) return { text: smallest.text };
			throw new Error(
				`Reflection did not make the observations smaller in ${reflectionAttempts} attempts`,
			);
		},
	};
}
