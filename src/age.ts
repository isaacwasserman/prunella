import type { ModelMessage } from "ai";
import type { TokensAfter } from "./utils";

export type PartAge =
	| {
			turns: number;
	  }
	| {
			steps: number;
	  }
	| {
			messages: number;
	  }
	| {
			/** Tokens of the original content of the parts after it. */
			tokens: number;
	  };

/** Whether a part is older than `ageLimit`, counted in user turns, parts, messages, or tokens after it. */
export function partIsOlderThan({
	messages,
	messageIndex,
	partIndex,
	ageLimit,
	tokensAfter,
}: {
	messages: ModelMessage[];
	messageIndex: number;
	partIndex: number;
	ageLimit: PartAge;
	tokensAfter: TokensAfter;
}): boolean {
	const later = messages.slice(messageIndex);
	if ("turns" in ageLimit) {
		const turns = later.filter(
			(message, i) => message.role !== "user" && later[i + 1]?.role === "user",
		).length;
		return turns > ageLimit.turns;
	}
	if ("steps" in ageLimit) {
		const parts = later.reduce(
			(total, message) =>
				total + (Array.isArray(message.content) ? message.content.length : 1),
			0,
		);
		return parts - (partIndex + 1) > ageLimit.steps;
	}
	if ("messages" in ageLimit) return later.length - 1 > ageLimit.messages;
	return tokensAfter(messageIndex, partIndex) > ageLimit.tokens;
}
