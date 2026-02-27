"""
Pattern 2: Multi-Turn Chat
The conversation history is manually maintained and passed with every
request so the model can reference earlier messages.
Best for: chatbots, tutoring, anything requiring context across exchanges.
"""

import anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-haiku-4-5-20251001"


def multi_turn_demo():
    """
    Automated demo version (no user input required).
    Shows how context carries across turns.
    """
    client = anthropic.Anthropic()

    # This list grows with every exchange — it IS the "memory"
    conversation_history = []

    exchanges = [
        "My name is Alex and I'm learning about machine learning.",
        "What's my name, and what topic am I studying?",
        "Can you suggest a beginner project for that topic?",
    ]

    print("=== Pattern 2: Multi-Turn Chat (Demo) ===\n")

    for user_input in exchanges:
        print(f"User: {user_input}")

        # Append the new user message to history
        conversation_history.append({
            "role": "user",
            "content": user_input
        })

        response = client.messages.create(
            model=MODEL,
            max_tokens=512,
            system="You are a friendly, helpful assistant. Remember everything the user tells you.",
            messages=conversation_history  # ← full history every time
        )

        assistant_reply = response.content[0].text

        # Append the assistant reply so the next turn includes it
        conversation_history.append({
            "role": "assistant",
            "content": assistant_reply
        })

        print(f"Assistant: {assistant_reply}\n")

    print(f"--- Total turns: {len(conversation_history)} messages in history ---")
    return conversation_history


def multi_turn_interactive():
    """
    Interactive version — type your own messages.
    Run this file directly: python patterns/multi_turn.py
    """
    client = anthropic.Anthropic()
    conversation_history = []

    print("=== Pattern 2: Multi-Turn Chat (Interactive) ===")
    print("Type 'quit' or 'exit' to end the conversation.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Conversation ended.")
            break

        conversation_history.append({"role": "user", "content": user_input})

        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system="You are a helpful assistant.",
            messages=conversation_history
        )

        reply = response.content[0].text
        conversation_history.append({"role": "assistant", "content": reply})

        print(f"Assistant: {reply}\n")

    return conversation_history


if __name__ == "__main__":
    multi_turn_interactive()