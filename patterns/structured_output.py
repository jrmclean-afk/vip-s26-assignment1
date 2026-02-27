"""
Pattern 3: Structured Outputs
Two sub-approaches:
  A) Prompt the model to return JSON, then parse it.
  B) Force a specific schema via tool_choice (more reliable).
Best for: pipelines that need to feed LLM output into other code,
          data extraction, form filling.
"""

import anthropic
import json
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-haiku-4-5-20251001"

# The JSON schema we want the model to follow
PROFILE_SCHEMA = {
    "type": "object",
    "properties": {
        "name":       {"type": "string",  "description": "Full name"},
        "age":        {"type": "integer", "description": "Age in years"},
        "occupation": {"type": "string",  "description": "Job title"},
        "skills":     {"type": "array", "items": {"type": "string"},
                       "description": "Top 3-5 skills"},
        "summary":    {"type": "string",  "description": "One-sentence bio"},
    },
    "required": ["name", "age", "occupation", "skills", "summary"]
}


# --- Approach A: Prompt Engineering ---
def structured_output_via_prompting():
    client = anthropic.Anthropic()

    print("=== Pattern 3A: Structured Output via Prompt Engineering ===\n")

    schema_str = json.dumps(PROFILE_SCHEMA, indent=2)
    prompt = (
        f"Create a fictional software engineer profile.\n\n"
        f"Return ONLY a valid JSON object matching this schema — no extra text:\n"
        f"{schema_str}"
    )

    response = client.messages.create(
        model=MODEL,
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}]
    )

    raw = response.content[0].text.strip()

    # Strip markdown code fences if the model wraps the JSON
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        parsed = json.loads(raw)
        print("Parsed profile:")
        print(json.dumps(parsed, indent=2))

        # Validate required fields
        missing = [f for f in PROFILE_SCHEMA["required"] if f not in parsed]
        if missing:
            print(f"\n⚠ Missing fields: {missing}")
        else:
            print("\n✓ All required fields present")

        return parsed
    except json.JSONDecodeError as e:
        print(f"JSON parse error: {e}")
        print(f"Raw response was:\n{raw}")
        return None


# --- Approach B: Tool Calling to Force Schema ---
def structured_output_via_tool():
    """
    Using tool_choice forces the model to call a specific tool,
    which means it MUST fill out the tool's input_schema.
    This is more reliable than prompt engineering alone.
    """
    client = anthropic.Anthropic()

    print("=== Pattern 3B: Structured Output via Forced Tool Call ===\n")

    tools = [
        {
            "name": "save_profile",
            "description": "Saves a structured user profile to the database.",
            "input_schema": PROFILE_SCHEMA
        }
    ]

    response = client.messages.create(
        model=MODEL,
        max_tokens=512,
        tools=tools,
        # Force the model to call exactly this tool — guarantees schema compliance
        tool_choice={"type": "tool", "name": "save_profile"},
        messages=[{"role": "user", "content": "Create a fictional data scientist profile."}]
    )

    for block in response.content:
        if block.type == "tool_use":
            print("Extracted structured data:")
            print(json.dumps(block.input, indent=2))
            return block.input

    return None


def structured_output_example():
    structured_output_via_prompting()
    print("\n" + "-" * 50 + "\n")
    structured_output_via_tool()


if __name__ == "__main__":
    structured_output_example()