import { describe, expect, mock, test } from "bun:test";
import type { ModelMessage } from "ai";
import { type MemoryJob, Prunella, type PrunellaHooks } from "./index";
import {
	conversation,
	createInMemoryStorage,
	createRecordingWriter,
	estimator,
	longTurn,
	sizeOf,
	textOf,
} from "./test-utils";

function createPrunella({
	limit,
	storage = createInMemoryStorage(),
	writer = createRecordingWriter().writer,
	thresholds = {},
	hooks,
	schedule,
}: {
	limit: number;
	storage?: ReturnType<typeof createInMemoryStorage>;
	writer?: ReturnType<typeof createRecordingWriter>["writer"];
	thresholds?: ConstructorParameters<typeof Prunella>[0]["thresholds"];
	hooks?: PrunellaHooks;
	schedule?: (job: MemoryJob) => void;
}) {
	const prunella = new Prunella({
		estimator,
		storage,
		writer,
		limit,
		keepRecent: { turns: 1 },
		minObserveTokens: 0,
		thresholds: {
			prune: { at: 10, to: 10 },
			observe: 10,
			observeEarly: 0,
			observeEvery: 10,
			reflect: 10,
			reflectEarly: 10,
			...thresholds,
		},
		hooks,
		schedule,
	});
	const prepare = (messages: ModelMessage[], mode?: "write" | "read") =>
		prunella.prepare({ messages, sessionId: "s", config: undefined, mode });
	const records = () => storage.stored.get("s")?.state.records ?? [];
	return { prunella, storage, prepare, records };
}

describe("Prunella", () => {
	test("over the observe threshold, the older turns become an observations record with the current task after it", async () => {
		const messages = conversation(20);
		const { prepare, records } = createPrunella({
			limit: sizeOf(messages),
			thresholds: { observe: 0.5 },
		});

		const result = await prepare(messages);

		expect(records()).toMatchObject([
			{ kind: "observation", status: "active", text: "🔴 observation 1" },
		]);
		const end = result.memoryEnd!;
		expect(textOf(result.messages[end - 2])).toContain("🔴 observation 1");
		expect(textOf(result.messages[end - 1])).toContain("task 1");
		expect(result.messages[0]).toEqual(messages[0]!);
		expect(result.messages.map(textOf).join()).not.toContain("Question 0:");
		expect(result.messages.map(textOf).join()).toContain("Question 19:");
	});

	test("a later observation adds a record and keeps the messages before it as they were", async () => {
		const { prepare } = createPrunella({
			limit: sizeOf(conversation(20)),
			thresholds: { observe: 0.5 },
		});

		const before = await prepare(conversation(20));
		const after = await prepare(conversation(30));

		const end = before.memoryEnd! - 1;
		expect(after.messages.slice(0, end)).toEqual(before.messages.slice(0, end));
		expect(after.messages.map(textOf).join()).toContain("🔴 observation 2");
		expect(after.messages.map(textOf).join()).not.toContain("task 1");
	});

	test("a background job is scheduled, its record waits as ready, and it activates at the threshold with no new call", async () => {
		const jobs: MemoryJob[] = [];
		const recording = createRecordingWriter();
		const { prunella, prepare, records } = createPrunella({
			limit: sizeOf(conversation(21)),
			writer: recording.writer,
			thresholds: { observe: 1, observeEvery: 0.05 },
			schedule: (job) => jobs.push(job),
		});

		const under = await prepare(conversation(20));
		expect(under.messages).toEqual(conversation(20));
		expect(jobs).toHaveLength(1);
		await prunella.runJob(jobs[0]!, undefined);
		expect(records()).toMatchObject([{ status: "ready" }]);

		const over = await prepare(conversation(21));
		expect(recording.calls.observe).toHaveLength(1);
		expect(records()).toMatchObject([{ status: "active" }]);
		expect(over.memoryEnd).toBeDefined();
	});

	test("a job that another Prunella on the same storage claimed is skipped", async () => {
		const jobs: MemoryJob[] = [];
		const storage = createInMemoryStorage();
		const recording = createRecordingWriter();
		const options = {
			limit: sizeOf(conversation(20)),
			storage,
			writer: recording.writer,
			thresholds: { observeEvery: 0.05 },
			schedule: (job: MemoryJob) => jobs.push(job),
		};
		const onJob = mock(async () => {});
		const first = createPrunella(options);
		const second = createPrunella({ ...options, hooks: { onJob } });

		await first.prepare(conversation(20));
		await second.prepare(conversation(20));
		await first.prunella.runJob(jobs[0]!, undefined);
		await second.prunella.runJob(jobs[1]!, undefined);

		expect(jobs[0]!.recordId).toBe(jobs[1]!.recordId);
		expect(recording.calls.observe).toHaveLength(1);
		expect(onJob).toHaveBeenCalledWith(
			expect.objectContaining({ phase: "skipped", background: true }),
		);
	});

	test("a turn waits for a job of this instance that holds the parts it needs", async () => {
		let release = () => {};
		const observeDelay = new Promise<void>((resolve) => {
			release = resolve;
		});
		const recording = createRecordingWriter({ observeDelay });
		const onJob = mock(async () => {});
		const { prepare, records } = createPrunella({
			limit: sizeOf(conversation(21)),
			writer: recording.writer,
			thresholds: { observe: 1, observeEvery: 0.05 },
			hooks: { onJob },
		});

		await prepare(conversation(20));
		await Bun.sleep(0);
		expect(records()).toMatchObject([{ status: "claimed" }]);
		const over = prepare(conversation(21));
		await Bun.sleep(0);
		release();
		const result = await over;

		expect(onJob).not.toHaveBeenCalledWith(
			expect.objectContaining({ phase: "started", background: false }),
		);
		expect(records()[0]).toMatchObject({ status: "active" });
		expect(result.memoryEnd).toBeDefined();
	});

	test("with getMessageDate, a user message on a new day starts with a date line", async () => {
		const messages: ModelMessage[] = [
			{ role: "user", content: "Cutover is two weeks from today." },
			{ role: "assistant", content: "Noted." },
			{ role: "user", content: "Also check the budget." },
			{ role: "assistant", content: "Done." },
			{ role: "user", content: "Push the cutover by 3 days." },
		];
		const days = [
			"2026-11-02",
			"2026-11-02",
			"2026-11-02",
			"2026-11-02",
			"2026-11-09",
		];
		const sentAt = new Map(
			messages.map((message, i) => [message, new Date(`${days[i]}T09:00:00Z`)]),
		);
		const prunella = new Prunella({
			estimator,
			storage: createInMemoryStorage(),
			writer: createRecordingWriter().writer,
			limit: 100_000,
			getMessageDate: (message) => sentAt.get(message),
		});

		const { messages: rendered } = await prunella.prepare({
			messages,
			sessionId: "s",
			config: undefined,
		});

		expect(textOf(rendered[0])).toBe(
			"[2026-11-02, Monday]\nCutover is two weeks from today.",
		);
		expect(textOf(rendered[2])).toBe("Also check the budget.");
		expect(textOf(rendered[4])).toStartWith("[2026-11-09, Monday]");
	});

	test("the observer still gets the time each dated message was sent", async () => {
		const messages = conversation(20);
		const sentAt = new Map(
			messages.map((message) => [message, new Date("2026-11-02T09:00:00Z")]),
		);
		const recording = createRecordingWriter();
		const prunella = new Prunella({
			estimator,
			storage: createInMemoryStorage(),
			writer: recording.writer,
			limit: sizeOf(messages),
			keepRecent: { turns: 1 },
			minObserveTokens: 0,
			thresholds: { observe: 0.5, prune: { at: 10, to: 10 } },
			getMessageDate: (message) => sentAt.get(message),
		});

		await prunella.prepare({ messages, sessionId: "s", config: undefined });

		expect(recording.calls.observe[0]!.transcript).toContain(
			'<user sentAt="2026-11-02 09:00 UTC">\n[2026-11-02, Monday]',
		);
	});

	test("a failed job marks its record failed and reports the error", async () => {
		const error = new Error("model down");
		const onJob = mock(async () => {});
		const { prepare, records } = createPrunella({
			limit: sizeOf(conversation(20)),
			writer: createRecordingWriter({ observeError: error }).writer,
			thresholds: { observe: 0.5 },
			hooks: { onJob },
		});

		await prepare(conversation(20));

		expect(records()).toMatchObject([{ status: "failed" }]);
		expect(onJob).toHaveBeenCalledWith(
			expect.objectContaining({ phase: "failed", error, background: false }),
		);
	});

	test("over the reflect threshold, the records become one reflection", async () => {
		const storage = createInMemoryStorage();
		const recording = createRecordingWriter({ reflections: ["🔴 merged"] });
		const limit = sizeOf(conversation(20));
		await createPrunella({
			limit,
			storage,
			writer: recording.writer,
			thresholds: { observe: 0.5 },
		}).prepare(conversation(20));
		const { prepare, records } = createPrunella({
			limit,
			storage,
			writer: recording.writer,
			thresholds: { observe: 0.5, reflect: 0.001 },
		});

		const result = await prepare(conversation(30));

		expect(records()).toMatchObject([
			{ kind: "reflection", status: "active", text: "🔴 merged" },
		]);
		expect(recording.calls.reflect[0]!.observations).toEqual([
			"🔴 observation 1",
			"🔴 observation 2",
		]);
		expect(result.messages.map(textOf).join()).toContain("🔴 merged");
	});

	test("read mode renders memory and writes nothing", async () => {
		const storage = createInMemoryStorage();
		const recording = createRecordingWriter();
		const writer = createPrunella({
			limit: sizeOf(conversation(20)),
			storage,
			thresholds: { observe: 0.5 },
		});
		await writer.prepare(conversation(20));
		const version = storage.stored.get("s")!.version;
		const reader = createPrunella({
			limit: sizeOf(conversation(20)),
			storage,
			writer: recording.writer,
			thresholds: { observe: 0.5, observeEvery: 0.01 },
		});

		const result = await reader.prepare(conversation(30), "read");

		expect(storage.stored.get("s")!.version).toBe(version);
		expect(recording.calls.observe).toHaveLength(0);
		expect(result.memoryEnd).toBeDefined();
	});

	test("over the prune threshold, old tool results become placeholders that recall restores", async () => {
		const messages: ModelMessage[] = [
			...longTurn(8),
			{ role: "assistant", content: "Done." },
			{ role: "user", content: "Next" },
			{ role: "assistant", content: "Ok." },
			{ role: "user", content: "Thanks" },
		];
		const { prunella, prepare, storage } = createPrunella({
			limit: sizeOf(messages),
			thresholds: { prune: { at: 0.9, to: 0.5 } },
		});

		const result = await prepare(messages);

		const prunedId = storage.stored.get("s")!.state.pruned[0]!;
		expect(result.messages.map(textOf).join()).toContain(prunedId);
		const recalled = await prunella.tools.recall.execute!(
			{ id: prunedId },
			{} as never,
		);
		expect(recalled).toContain("step 0 step 0");
	});

	test("recall returns the original messages of a record", async () => {
		const { prunella, prepare, records } = createPrunella({
			limit: sizeOf(conversation(20)),
			thresholds: { observe: 0.5 },
		});

		await prepare(conversation(20));

		const recalled = await prunella.tools.recall.execute!(
			{ id: records()[0]!.id },
			{} as never,
		);
		expect(recalled).toContain("Question 0:");
	});

	test("a latest user message larger than the limit is cut to its start, and recall pages through the rest", async () => {
		const paste = `start ${"word ".repeat(20000)}end`;
		const messages: ModelMessage[] = [
			...conversation(2),
			{ role: "user", content: paste },
		];
		const limit = 4000;
		const { prunella, prepare } = createPrunella({ limit });

		const result = await prepare(messages);

		expect(sizeOf(result.messages)).toBeLessThanOrEqual(limit);
		const shown = textOf(result.messages.at(-1));
		expect(shown.startsWith("start word")).toBe(true);
		const id = shown.match(/id "([^"]+)" and offset (\d+)/)!;
		const page = String(
			await prunella.tools.recall.execute!(
				{ id: id[1]!, offset: Number(id[2]) },
				{} as never,
			),
		);
		expect(page).toContain(`Characters ${id[2]} to`);
		expect(page.length).toBeLessThan(paste.length);
	});

	test("after a failed observation, no new observation starts until retryAfterMs has passed", async () => {
		const recording = createRecordingWriter({
			observeError: new Error("down"),
		});
		const { prepare } = createPrunella({
			limit: sizeOf(conversation(20)),
			writer: recording.writer,
			thresholds: { observe: 0.5 },
		});

		await prepare(conversation(20));
		await prepare(conversation(21));
		await prepare(conversation(22));

		expect(recording.calls.observe).toHaveLength(1);
	});

	test("a request over the limit is cut to fit, even when observation fails", async () => {
		const messages: ModelMessage[] = [
			...longTurn(8),
			{ role: "user", content: "Thanks" },
		];
		const limit = Math.round(sizeOf(messages) / 2);
		const { prepare } = createPrunella({
			limit,
			writer: createRecordingWriter({ observeError: new Error("down") }).writer,
			thresholds: { observe: 0.5 },
		});

		const result = await prepare(messages);

		expect(sizeOf(result.messages)).toBeLessThanOrEqual(limit);
		expect(textOf(result.messages.at(-1))).toBe("Thanks");
	});
});
