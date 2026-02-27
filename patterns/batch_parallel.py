"""
Pattern 7: Batch / Parallel Requests with Rate-Limit Handling
Uses Python's asyncio + the AsyncAnthropic client to fire multiple
requests concurrently, while a semaphore caps how many run at once.
Exponential back-off retries on rate-limit errors.
Best for: bulk data processing, evaluation pipelines, dataset generation.
"""

import anthropic
import asyncio
import time
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-haiku-4-5-20251001"

MAX_CONCURRENT = 3      # max simultaneous in-flight requests
MAX_RETRIES = 3         # retries on rate-limit
BASE_BACKOFF = 2.0      # seconds for first back-off; doubles each retry


# ── Single async request with retry logic ─────────────────────────────────────

async def call_api(
    client: anthropic.AsyncAnthropic,
    prompt: str,
    req_id: int,
    semaphore: asyncio.Semaphore,
) -> dict:
    async with semaphore:               # honour concurrency cap
        for attempt in range(1, MAX_RETRIES + 1):
            t0 = time.perf_counter()
            try:
                response = await client.messages.create(
                    model=MODEL,
                    max_tokens=128,
                    messages=[{"role": "user", "content": prompt}],
                )
                return {
                    "id":       req_id,
                    "prompt":   prompt,
                    "response": response.content[0].text.strip(),
                    "tokens":   response.usage.output_tokens,
                    "time":     round(time.perf_counter() - t0, 2),
                    "status":   "success",
                    "attempts": attempt,
                }

            except anthropic.RateLimitError:
                wait = BASE_BACKOFF * (2 ** (attempt - 1))
                print(f"  [req {req_id}] Rate limited (attempt {attempt}/{MAX_RETRIES}). "
                      f"Waiting {wait:.0f}s …")
                await asyncio.sleep(wait)

            except anthropic.APIError as exc:
                return {
                    "id":       req_id,
                    "prompt":   prompt,
                    "error":    str(exc),
                    "status":   "api_error",
                    "attempts": attempt,
                }

        # Exhausted retries
        return {
            "id":       req_id,
            "prompt":   prompt,
            "error":    "Rate limit retries exhausted",
            "status":   "failed",
            "attempts": MAX_RETRIES,
        }


# ── Batch runner ──────────────────────────────────────────────────────────────

async def run_batch(prompts: list[str]) -> list[dict]:
    client    = anthropic.AsyncAnthropic()
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)

    tasks = [
        call_api(client, prompt, idx, semaphore)
        for idx, prompt in enumerate(prompts)
    ]
    # asyncio.gather runs all tasks concurrently (respecting the semaphore)
    return await asyncio.gather(*tasks)


# ── Main demo ─────────────────────────────────────────────────────────────────

def parallel_batch_example():
    prompts = [
        "What is the capital of France?",
        "Explain recursion in one sentence.",
        "What does CPU stand for?",
        "Name one advantage of using Git.",
        "What is 17 multiplied by 13?",
        "What language is Django written in?",
        "Define 'latency' in one sentence.",
        "What does JSON stand for?",
    ]

    print("=== Pattern 7: Batch / Parallel Requests ===")
    print(f"Sending {len(prompts)} requests | max concurrent: {MAX_CONCURRENT}\n")

    wall_start = time.perf_counter()
    results    = asyncio.run(run_batch(prompts))
    wall_time  = time.perf_counter() - wall_start

    # ── Print results table ───────────────────────────────────────────────────
    print(f"\n{'ID':<4} {'Status':<12} {'Time':>6}  {'Response (truncated)'}")
    print("-" * 70)
    for r in results:
        if r["status"] == "success":
            preview = r["response"][:55].replace("\n", " ")
            print(f"{r['id']:<4} {'✓ success':<12} {r['time']:>5}s  {preview}")
        else:
            print(f"{r['id']:<4} {'✗ ' + r['status']:<12} {'—':>6}  {r.get('error','')[:55]}")

    # ── Summary ───────────────────────────────────────────────────────────────
    ok      = [r for r in results if r["status"] == "success"]
    failed  = [r for r in results if r["status"] != "success"]
    serial  = sum(r.get("time", 0) for r in ok)

    print(f"\n--- Summary ---")
    print(f"  Total requests  : {len(prompts)}")
    print(f"  Successful      : {len(ok)}")
    print(f"  Failed          : {len(failed)}")
    print(f"  Wall-clock time : {wall_time:.2f}s  (parallel)")
    print(f"  Sum of req times: {serial:.2f}s  (what sequential would take)")
    if serial > 0:
        print(f"  Speed-up        : {serial / wall_time:.1f}×")

    return results


if __name__ == "__main__":
    parallel_batch_example()