// EcoRoute live-call relay (Netlify Function).
//
// The browser cannot hold the Anthropic API key, so this function makes the
// real Claude call and returns ONLY what the footprint model needs: the token
// counts Anthropic reports, how long the call took, and the answer text.
// All energy / carbon / water arithmetic stays in ecoroute/calculator.py,
// which the page runs in the browser via Pyodide.

import Anthropic from "@anthropic-ai/sdk";

const MODEL = "claude-opus-5-5";
const MAX_PROMPT_CHARS = 2000;
const MAX_OUTPUT_TOKENS = 1024; // hard cost ceiling per public request

const client = new Anthropic(); // reads ANTHROPIC_API_KEY from the Netlify env

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });

export default async (req: Request) => {
  if (req.method !== "POST") return json(405, { error: "POST only" });

  let body: { prompt?: unknown; passcode?: unknown };
  try {
    body = await req.json();
  } catch {
    return json(400, { error: "Body must be JSON" });
  }

  // Optional gate so strangers can't spend the API credit.
  const passcode = process.env.DEMO_PASSCODE;
  if (passcode && body.passcode !== passcode) {
    return json(401, { error: "Wrong or missing demo passcode" });
  }

  const prompt = typeof body.prompt === "string" ? body.prompt.trim() : "";
  if (!prompt) return json(400, { error: "Prompt is empty" });
  if (prompt.length > MAX_PROMPT_CHARS) {
    return json(400, { error: `Prompt is limited to ${MAX_PROMPT_CHARS} characters` });
  }

  const started = Date.now();
  try {
    const response = await client.beta.messages.create({
      model: MODEL,
      max_tokens: MAX_OUTPUT_TOKENS,
      output_config: { effort: "low" },
      betas: ["server-side-fallback-2026-07-01"],
      fallbacks: "default",
      system:
        "You are answering questions on a live class demo page. Reply in at most " +
        "150 words of plain text.",
      messages: [{ role: "user", content: prompt }],
    });
    const durationMs = Date.now() - started;

    const text = response.content
      .flatMap((block) => (block.type === "text" ? [block.text] : []))
      .join("\n")
      .trim();

    return json(200, {
      text:
        response.stop_reason === "refusal"
          ? "(Claude declined this request.)"
          : text || "(No text returned.)",
      model: response.model,
      stop_reason: response.stop_reason,
      // output_tokens includes Claude's internal thinking tokens, which are
      // real compute and therefore belong in the footprint.
      input_tokens: response.usage.input_tokens,
      output_tokens: response.usage.output_tokens,
      duration_ms: durationMs,
    });
  } catch (error) {
    if (error instanceof Anthropic.AuthenticationError) {
      return json(500, { error: "Server API key is missing or invalid" });
    }
    if (error instanceof Anthropic.RateLimitError) {
      return json(429, { error: "Rate limited by Anthropic, try again shortly" });
    }
    if (error instanceof Anthropic.APIError) {
      return json(502, { error: `Anthropic API error ${error.status}: ${error.message}` });
    }
    return json(502, { error: "Could not reach the Anthropic API" });
  }
};

export const config = { path: "/api/ask" };
