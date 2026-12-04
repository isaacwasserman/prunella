/**
 * Runs single large turns through Prunella with a fake memory model and
 * reports the largest request and the steps over the limit. No model calls.
 * Usage: `bun eval/big-turn.ts`.
 */
import type { ModelMessage } from "ai";
import { Prunella } from "../src/index";
import {
	createInMemoryStorage,
	createRecordingWriter,
	estimator,
	sizeOf,
} from "../src/test-utils";

const limit = 8000;
function turn(
	steps: number,
	resultChars: (i: number) => number,
	user = "Do the big task",
): ModelMessage[] {
	const m: ModelMessage[] = [{ role: "user", content: user }];
	for (let i = 0; i < steps; i++) {
		const id = `c${i}`;
		m.push({
			role: "assistant",
			content: [
				{ type: "text", text: `Step ${i}.` },
				{ type: "tool-call", toolCallId: id, toolName: "fetch", input: { i } },
			],
		});
		m.push({
			role: "tool",
			content: [
				{
					type: "tool-result",
					toolCallId: id,
					toolName: "fetch",
					output: { type: "text", value: `r${i} `.repeat(resultChars(i) / 4) },
				},
			],
		});
	}
	return m;
}
async function run(
	name: string,
	messages: ModelMessage[],
	writerError = false,
) {
	const { writer, calls } = createRecordingWriter(
		writerError ? { observeError: new Error("down") } : {},
	);
	const p = new Prunella({
		estimator,
		storage: createInMemoryStorage(),
		writer,
		limit,
	});
	let worst = 0;
	let over = 0;
	let steps = 0;
	for (let end = 1; end <= messages.length; end++) {
		if (messages[end] && messages[end]!.role !== "assistant") continue;
		steps++;
		const { messages: out } = await p.prepare({
			messages: messages.slice(0, end),
			sessionId: "s",
			config: undefined,
		});
		const size = sizeOf(out);
		worst = Math.max(worst, size);
		if (size > limit) over++;
	}
	console.log(
		`${name}: raw ${sizeOf(messages)}, steps ${steps}, worst ${worst}, over limit ${over}, observe calls ${calls.observe.length}, reflect ${calls.reflect.length}`,
	);
}
await run(
	"60 steps x ~1.5k tokens",
	turn(60, () => 6000),
);
await run(
	"60 steps, memory model down",
	turn(60, () => 6000),
	true,
);
await run(
	"300 tiny steps x ~15 tokens",
	turn(300, () => 60),
);
await run(
	"one result of ~20k tokens",
	turn(3, (i) => (i === 1 ? 80000 : 400)),
);
await run(
	"latest result ~20k tokens",
	turn(3, (i) => (i === 2 ? 80000 : 400)),
);
await run(
	"user message ~20k tokens",
	turn(2, () => 400, `paste: ${"word ".repeat(20000)}`),
);
{
	const messages = turn(3, (i) => (i === 2 ? 80000 : 400));
	const p = new Prunella({
		estimator,
		storage: createInMemoryStorage(),
		writer: createRecordingWriter().writer,
		limit,
	});
	const { messages: out } = await p.prepare({
		messages,
		sessionId: "s",
		config: undefined,
	});
	const last = out.at(-1)!;
	const text =
		Array.isArray(last.content) &&
		last.content[0]?.type === "tool-result" &&
		last.content[0].output.type === "text"
			? last.content[0].output.value
			: "";
	console.log(
		"latest result shown:",
		text.length,
		"chars; tail:",
		text.slice(-160),
	);
	const id = text.match(/id "([^"]+)"/)?.[1]!;
	const page = await p.tools.recall.execute!(
		{ id, offset: 20000 },
		{} as never,
	);
	console.log(
		"recall page:",
		String(page).length,
		"chars;",
		String(page).slice(-90),
	);
}
