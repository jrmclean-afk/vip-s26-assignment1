# vip-s26-assignment1

Exploring 7 different ways to communicate with an LLM via the
**Anthropic API** using **claude-haiku-4-5-20251001**.

## Patterns Implemented

| # | Pattern | File |
|---|---------|------|
| 1 | Single-Turn Request/Response | `patterns/single_turn.py` |
| 2 | Multi-Turn Chat | `patterns/multi_turn.py` |
| 3 | Structured Outputs (prompt + tool-forced) | `patterns/structured_output.py` |
| 4 | Tool / Function Calling | `patterns/tool_calling.py` |
| 5 | Streaming Responses | `patterns/streaming.py` |
| 6 | RAG-Style (Retrieve → Augment → Generate) | `patterns/rag_style.py` |
| 7 | Batch / Parallel Requests + Rate-Limit Handling | `patterns/batch_parallel.py` |

## Setup

### 1. Clone and enter the repo
```bash
git clone https://github.com/YOUR_USERNAME/llm-interaction-patterns.git
cd llm-interaction-patterns
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv
source venv/bin/activate      # Mac/Linux
# venv\Scripts\activate       # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your API key
```bash
cp .env.example .env
# Open .env and paste your Anthropic API key
```
Get a key at https://console.anthropic.com

## Running

### Run all patterns at once
```bash
python run_all.py
```

### Run individual patterns
```bash
python patterns/single_turn.py
python patterns/multi_turn.py        # interactive chat mode
python patterns/structured_output.py
python patterns/tool_calling.py
python patterns/streaming.py
python patterns/rag_style.py
python patterns/batch_parallel.py
```

## Dependencies

| Package | Purpose |
|---------|---------|
| `anthropic` | Anthropic Python SDK (sync + async clients, streaming) |
| `python-dotenv` | Load `ANTHROPIC_API_KEY` from `.env` file |