"""
Pattern 5: Streaming Responses
Tokens arrive and are printed as they are generated instead of waiting
for the full response. Gives a "typewriter" effect and reduces perceived
latency for the user.
Best for: chat UIs, long-form generation, real-time dashboards.
"""

import anthropic
import time
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-haiku-4-5-20251001"


def streaming_basic():
    """Simple streaming — print each text chunk as it arrives."""
    client = anthropic.Anthropic()

    prompt = (
        "Write a short story (around 150 words) about a robot who "
        "discovers what it means to be creative."
    )

    print("=== Pattern 5A: Basic Streaming ===")
    print(f"Prompt: {prompt}\n")
    print("Response (arriving token-by-token):")
    print("-" * 50)

    start = time.time()
    full_text = ""
    chunk_count = 0

    with client.messages.stream(
        model=MODEL,
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for chunk in stream.text_stream:   # yields text deltas
            print(chunk, end="", flush=True)
            full_text += chunk
            chunk_count += 1

    elapsed = time.time() - start

    print("\n" + "-" * 50)
    print(f"\nStats:")
    print(f"  Elapsed time  : {elapsed:.2f}s")
    print(f"  Chunks received: {chunk_count}")
    print(f"  Characters    : {len(full_text)}")

    return full_text


def streaming_with_metadata():
    """
    Streaming with event-level access — lets you inspect start/stop
    events and grab usage stats from the final message object.
    """
    client = anthropic.Anthropic()

    print("\n=== Pattern 5B: Streaming with Event Metadata ===\n")

    with client.messages.stream(
        model=MODEL,
        max_tokens=256,
        messages=[{
            "role": "user",
            "content": "Give me 3 tips for writing clean Python code."
        }],
    ) as stream:
        # on_stream_event is called for every event; we handle specific ones
        for event in stream:
            etype = type(event).__name__

            if etype == "RawMessageStartEvent":
                print(f"[Stream started — model: {event.message.model}]\n")

            elif etype == "RawContentBlockDeltaEvent":
                if hasattr(event.delta, "text"):
                    print(event.delta.text, end="", flush=True)

            elif etype == "RawMessageStopEvent":
                print("\n\n[Stream finished]")

        # After the context manager closes, usage stats are available
        final = stream.get_final_message()
        print(f"Usage — input tokens: {final.usage.input_tokens}, "
              f"output tokens: {final.usage.output_tokens}")


def streaming_example():
    streaming_basic()
    streaming_with_metadata()


if __name__ == "__main__":
    streaming_example()