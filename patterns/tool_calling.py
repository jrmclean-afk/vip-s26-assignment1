"""
Pattern 4: Tool / Function Calling
The model reads the tool definitions and decides ON ITS OWN whether
and which tools to call. We run an "agentic loop" until the model
signals it's done (stop_reason == "end_turn").
Best for: agents, assistants that need live data, calculators, etc.
"""

import anthropic
import json
import math
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-haiku-4-5-20251001"


# ── Real Python functions the model can trigger ──────────────────────────────

def get_weather(city: str, unit: str = "celsius") -> dict:
    """Simulated weather data (replace with a real API in production)."""
    mock_data = {
        "New York": {"temp_c": 22, "condition": "Sunny",        "humidity": 60},
        "London":   {"temp_c": 15, "condition": "Cloudy",       "humidity": 75},
        "Tokyo":    {"temp_c": 28, "condition": "Partly Cloudy","humidity": 80},
        "Paris":    {"temp_c": 18, "condition": "Rainy",        "humidity": 85},
    }
    data = mock_data.get(city, {"temp_c": 20, "condition": "Unknown", "humidity": 50})
    temp = data["temp_c"] if unit == "celsius" else (data["temp_c"] * 9 / 5) + 32
    return {
        "city": city,
        "temperature": round(temp, 1),
        "unit": unit,
        "condition": data["condition"],
        "humidity": data["humidity"],
    }


def calculate(expression: str) -> dict:
    """Safely evaluate a math expression."""
    safe_env = {
        "abs": abs, "round": round, "min": min, "max": max,
        "sqrt": math.sqrt, "pow": math.pow, "log": math.log,
        "pi": math.pi, "e": math.e,
    }
    try:
        result = eval(expression, {"__builtins__": {}}, safe_env)
        return {"expression": expression, "result": result, "success": True}
    except Exception as exc:
        return {"expression": expression, "error": str(exc), "success": False}


# Tool dispatcher — maps tool name → Python function
TOOL_REGISTRY = {
    "get_weather": get_weather,
    "calculate":   calculate,
}


def dispatch_tool(name: str, tool_input: dict) -> str:
    fn = TOOL_REGISTRY.get(name)
    if fn is None:
        return json.dumps({"error": f"Unknown tool: {name}"})
    result = fn(**tool_input)
    return json.dumps(result)


# ── Tool schemas the model sees ───────────────────────────────────────────────

TOOLS = [
    {
        "name": "get_weather",
        "description": "Returns current weather conditions for a given city.",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. 'Tokyo'"},
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit (default: celsius)",
                },
            },
            "required": ["city"],
        },
    },
    {
        "name": "calculate",
        "description": "Evaluates a mathematical expression and returns the result.",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "A math expression, e.g. 'sqrt(144) + 10'",
                }
            },
            "required": ["expression"],
        },
    },
]


# ── Agentic loop ──────────────────────────────────────────────────────────────

def tool_calling_example():
    client = anthropic.Anthropic()

    user_message = (
        "What's the weather like in Tokyo and Paris right now? "
        "Also, what is sqrt(256) + 100?"
    )

    messages = [{"role": "user", "content": user_message}]

    print("=== Pattern 4: Tool / Function Calling ===")
    print(f"User: {user_message}\n")

    # The loop continues until the model stops calling tools
    iteration = 0
    while True:
        iteration += 1
        print(f"--- LLM call #{iteration} ---")

        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            tools=TOOLS,
            messages=messages,
        )

        print(f"Stop reason: {response.stop_reason}")

        # ── Model is done, print final answer ─────────────────────────────────
        if response.stop_reason == "end_turn":
            for block in response.content:
                if hasattr(block, "text"):
                    print(f"\nFinal answer:\n{block.text}")
            break

        # ── Model wants to call one or more tools ─────────────────────────────
        if response.stop_reason == "tool_use":
            # Add the assistant turn (may contain text + tool_use blocks)
            messages.append({"role": "assistant", "content": response.content})

            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"\n  Tool call → {block.name}({block.input})")
                    result_str = dispatch_tool(block.name, block.input)
                    print(f"  Tool result → {result_str}")

                    tool_results.append({
                        "type":        "tool_result",
                        "tool_use_id": block.id,
                        "content":     result_str,
                    })

            # Feed all tool results back to the model in one user turn
            messages.append({"role": "user", "content": tool_results})

        else:
            print(f"Unexpected stop reason: {response.stop_reason}")
            break

    return messages


if __name__ == "__main__":
    tool_calling_example()