import { createAmazonBedrock } from "@ai-sdk/amazon-bedrock";
import { fromSSO } from "@aws-sdk/credential-providers";
import { createUsageEstimator } from "@tokenxl/count";
import { CASES } from "./cases";

/** Claude Haiku 5.5 on Amazon Bedrock, with the credentials of `AWS_PROFILE` (default `ottoguard-dev`). */
export const bedrockModel = createAmazonBedrock({
	region: "us-east-1",
	credentialProvider: fromSSO({
		profile: process.env.AWS_PROFILE ?? "ottoguard-dev",
	}),
})("us.anthropic.claude-haiku-5-5");

export const estimator = createUsageEstimator("anthropic/claude-sonnet-5.5");

/** `[limit] [case,case]` from the command line. */
export const limit = Number(process.argv[2] ?? 8000);
const only = process.argv[3]?.split(",");
export const selectedCases = CASES.filter(
	(evalCase) => !only || only.includes(evalCase.name),
);
