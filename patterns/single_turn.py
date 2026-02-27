"""
Pattern 1: Single-Turn Request/Response
One prompt in → one complete response out.
No conversation history is kept between calls.
Best for: one-off questions, text generation, summarization.
"""

import anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-haiku-4-5-20251001"


def single_turn_example():
    client = anthropic.Anthropic()

    prompt = "Explain what an API is in 2-3 sentences, using an analogy."

    print("=== Pattern 1: Single-Turn Request/Response ===")
    print(f"Prompt: {prompt}\n")

    response = client.messages.create(
        model=MODEL,
        max_tokens=512,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    print(f"Response:\n{response.content[0].text}")
    print(f"\n--- Metadata ---")
    print(f"Model:         {response.model}")
    print(f"Stop reason:   {response.stop_reason}")
    print(f"Input tokens:  {response.usage.input_tokens}")
    print(f"Output tokens: {response.usage.output_tokens}")

    return response


if __name__ == "__main__":
    single_turn_example()