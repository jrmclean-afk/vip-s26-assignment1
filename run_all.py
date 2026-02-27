"""
run_all.py
Run every interaction pattern back-to-back.
Usage:  python run_all.py
"""

from patterns.single_turn       import single_turn_example
from patterns.multi_turn        import multi_turn_demo
from patterns.structured_output import structured_output_example
from patterns.tool_calling      import tool_calling_example
from patterns.streaming         import streaming_example
from patterns.rag_style         import rag_query
from patterns.batch_parallel    import parallel_batch_example


PATTERNS = [
    ("1. Single-Turn Request/Response", single_turn_example),
    ("2. Multi-Turn Chat",              multi_turn_demo),
    ("3. Structured Outputs",           structured_output_example),
    ("4. Tool / Function Calling",      tool_calling_example),
    ("5. Streaming Responses",          streaming_example),
    ("6. RAG-Style Query",
     lambda: rag_query("How do neural networks relate to deep learning?")),
    ("7. Batch / Parallel Requests",    parallel_batch_example),
]


def divider(title: str):
    bar = "=" * 60
    print(f"\n{bar}")
    print(f"  {title}")
    print(f"{bar}\n")


if __name__ == "__main__":
    for name, fn in PATTERNS:
        divider(name)
        try:
            fn()
        except Exception as exc:
            print(f"[ERROR in {name}]: {exc}")
            import traceback
            traceback.print_exc()
        print()   # breathing room between patterns