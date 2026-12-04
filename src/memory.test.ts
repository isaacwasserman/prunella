import { describe, expect, test } from "bun:test";
import {
	type MemoryEvent,
	type MemoryState,
	applyMemoryEvents,
	createMemoryState,
} from "./memory";

function apply(events: MemoryEvent[], state = createMemoryState()) {
	return applyMemoryEvents(state, events);
}

const observe = (id: string, partIds: string[]): MemoryEvent => ({
	type: "claimed",
	record: { id, kind: "observation", partIds, replaces: [] },
	at: 1,
});
const reflect = (id: string, replaces: string[]): MemoryEvent => ({
	type: "claimed",
	record: { id, kind: "reflection", partIds: [], replaces },
	at: 1,
});
const written = (id: string, text = id): MemoryEvent => ({
	type: "written",
	id,
	text,
	at: 2,
});
const activated = (id: string): MemoryEvent => ({
	type: "activated",
	id,
	at: 3,
});

function activeState(): MemoryState {
	return apply([
		observe("a", ["p1", "p2"]),
		written("a"),
		activated("a"),
		observe("b", ["p3"]),
		written("b"),
		activated("b"),
	]).state;
}

describe("applyMemoryEvent", () => {
	test("an observation cannot claim a part that another record holds", () => {
		const { accepted } = apply([
			observe("a", ["p1", "p2"]),
			observe("b", ["p2", "p3"]),
			observe("c", ["p3"]),
		]);
		expect(accepted).toEqual([true, false, true]);
	});

	test("a claim with the ID of a record that exists is rejected, so two runs cannot start the same job", () => {
		const { accepted } = apply([observe("a", ["p1"]), observe("a", ["p1"])]);
		expect(accepted).toEqual([true, false]);
	});

	test("a reflection covers the parts of the records it replaces", () => {
		const { state } = apply([reflect("r", ["a", "b"])], activeState());
		expect(state.records.find((record) => record.id === "r")?.partIds).toEqual([
			"p1",
			"p2",
			"p3",
		]);
	});

	test("a reflection cannot claim a record that is not active or that another reflection claimed", () => {
		const { accepted } = apply(
			[
				reflect("r1", ["a", "missing"]),
				reflect("r2", ["a"]),
				reflect("r3", ["a", "b"]),
			],
			activeState(),
		);
		expect(accepted).toEqual([false, true, false]);
	});

	test("a result for a record that is gone is rejected", () => {
		const { accepted } = apply([
			observe("a", ["p1"]),
			{ type: "released", id: "a" },
			written("a"),
		]);
		expect(accepted).toEqual([true, true, false]);
	});

	test("an observation does not activate over a part that an active record covers", () => {
		const base = apply([observe("a", ["p1"]), written("a")]).state;
		const overlapping: MemoryState = {
			...base,
			records: [
				...base.records,
				{
					id: "b",
					kind: "observation",
					status: "active",
					partIds: ["p1"],
					replaces: [],
					text: "b",
					updatedAt: 0,
				},
			],
		};
		expect(apply([activated("a")], overlapping).accepted).toEqual([false]);
	});

	test("an activated reflection removes the records it replaces", () => {
		const { state } = apply(
			[reflect("r", ["a", "b"]), written("r"), activated("r")],
			activeState(),
		);
		expect(state.records.map((record) => [record.id, record.status])).toEqual([
			["r", "active"],
		]);
	});

	test("a reflection does not activate after a record it replaces is gone", () => {
		const { accepted } = apply(
			[
				reflect("r", ["a", "b"]),
				written("r"),
				{ type: "released", id: "b" },
				activated("r"),
			],
			activeState(),
		);
		expect(accepted).toEqual([true, true, true, false]);
	});

	test("pruning only adds parts, and a record that covers a pruned part removes it", () => {
		const { state, accepted } = apply([
			{ type: "pruned", partIds: ["p1", "p2"] },
			{ type: "pruned", partIds: ["p1"] },
			observe("a", ["p1"]),
			written("a"),
			activated("a"),
		]);
		expect(accepted).toEqual([true, false, true, true, true]);
		expect(state.pruned).toEqual(["p2"]);
	});

	test("a failed job keeps its record as failed", () => {
		const { state } = apply([
			observe("a", ["p1"]),
			{ type: "failed", id: "a", at: 5 },
		]);
		expect(state.records[0]).toMatchObject({ status: "failed", updatedAt: 5 });
	});
});
