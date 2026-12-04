/**
 * Runs each synthetic conversation through Prunella one step at a time, with
 * a real model for memory and for answers, and checks the answers to
 * questions about early details. Usage: `bun eval/run.ts [limit] [case,case]`.
 */
import { type ModelMessage, generateText, stepCountIs } from "ai";
import { Prunella } from "../src/index";
import { createInMemoryStorage } from "../src/test-utils";
import type { EvalCase } from "./cases";
import { bedrockModel, estimator, limit, selectedCases } from "./setup";

const model = bedrockModel;

const ANSWER_INSTRUCTIONS =
	"Answer the user's last question from the conversation, in one or two sentences. Quote exact values. When a detail was pruned or is only in a summary, call the recall tool to read the original.";

async function answer(messages: ModelMessage[], question: string, tools = {}) {
	const result = await generateText({
		model,
		instructions: ANSWER_INSTRUCTIONS,
		messages: [...messages, { role: "user", content: question }],
		tools,
		stopWhen: stepCountIs(5),
	});
	const recalls = result.steps.flatMap((step) => step.toolCalls).length;
	return { text: result.text, recalls };
}

function grade(
	text: string,
	expect: string[][],
	reject: string[] = [],
	exact: string[] = [],
): boolean {
	const lower = text.toLowerCase();
	return (
		exact.every((option) => text.includes(option)) &&
		expect.every((group) =>
			group.some((option) => lower.includes(option.toLowerCase())),
		) &&
		reject.every((option) => !lower.includes(option.toLowerCase()))
	);
}

async function runCase(evalCase: EvalCase) {
	const jobs = { observe: 0, reflect: 0, failed: 0 };
	const running: Promise<void>[] = [];
	const memory = createInMemoryStorage();
	const prunella = new Prunella({
		estimator,
		storage: memory,
		model,
		limit,
		getMessageDate: (message) => evalCase.sentAt.get(message),
		waitUntil: (promise) => running.push(promise),
		hooks: {
			onJob: ({ phase, job, error }) => {
				if (phase === "started") jobs[job.type]++;
				if (phase === "failed") {
					jobs.failed++;
					console.error(`  ${job.type} failed:`, error);
				}
			},
		},
	});
	const sessionId = evalCase.name;

	for (let end = 1; end <= evalCase.messages.length; end++) {
		const next = evalCase.messages[end];
		if (next && next.role !== "user") continue;
		await prunella.prepare({
			messages: evalCase.messages.slice(0, end),
			instructions: ANSWER_INSTRUCTIONS,
			sessionId,
			config: undefined,
		});
		await Promise.all(running.splice(0));
	}

	const raw = estimator.count({ messages: evalCase.messages });
	const state = memory.stored.get(sessionId)?.state;
	console.log(
		`\n## ${evalCase.name}: ${raw} raw tokens, limit ${limit}, ${jobs.observe} observations, ${jobs.reflect} reflections, ${jobs.failed} failed`,
	);
	for (const record of state?.records ?? []) {
		console.log(`\n[${record.kind} ${record.status}]\n${record.text}`);
		if (record.currentTask) console.log(`(task: ${record.currentTask})`);
	}

	let passed = 0;
	let baselinePassed = 0;
	for (const { question, expect, reject, exact } of evalCase.questions) {
		const messages = [
			...evalCase.messages,
			{ role: "user", content: question } satisfies ModelMessage,
		];
		const prepared = await prunella.prepare({
			messages,
			instructions: ANSWER_INSTRUCTIONS,
			sessionId,
			config: undefined,
			mode: "read",
		});
		const rendered = prepared.messages.slice(0, -1);
		const tokens = estimator.count({ messages: prepared.messages });
		const withMemory = await answer(rendered, question, prunella.tools);
		/* Bedrock drops tool messages from a request with no tools. */
		const baseline = await answer(evalCase.messages, question, prunella.tools);
		const ok = grade(withMemory.text, expect, reject, exact);
		const baselineOk = grade(baseline.text, expect, reject, exact);
		passed += ok ? 1 : 0;
		baselinePassed += baselineOk ? 1 : 0;
		console.log(
			`\n${ok ? "PASS" : "FAIL"} (baseline ${baselineOk ? "PASS" : "FAIL"}, ${tokens} tokens, ${withMemory.recalls} recalls) ${question}\n  memory: ${withMemory.text.replaceAll("\n", " ")}${ok ? "" : `\n  baseline: ${baseline.text.replaceAll("\n", " ")}`}`,
		);
	}
	return { passed, baselinePassed, total: evalCase.questions.length };
}

let passed = 0;
let baselinePassed = 0;
let total = 0;
for (const evalCase of selectedCases) {
	const result = await runCase(evalCase);
	passed += result.passed;
	baselinePassed += result.baselinePassed;
	total += result.total;
}
console.log(
	`\n# ${passed}/${total} with memory, ${baselinePassed}/${total} with the full conversation`,
);
