"""
Pattern 6: RAG-Style (Retrieval-Augmented Generation)
Steps:
  1. Store documents in a knowledge base.
  2. When a question arrives, RETRIEVE the most relevant documents.
  3. AUGMENT the prompt with those documents as context.
  4. Call the LLM so it grounds its answer in retrieved facts.

Here we use simple keyword scoring as the retriever.
In production you'd use vector embeddings (e.g. with pgvector, Pinecone, etc.)
Best for: Q&A over private/domain-specific docs, reducing hallucinations.
"""

import anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-haiku-4-5-20251001"


# ── Knowledge base ────────────────────────────────────────────────────────────
# In a real system this would be a vector store or search index.

KNOWLEDGE_BASE = [
    {
        "id": 1,
        "title": "Python Basics",
        "content": (
            "Python is a high-level, interpreted programming language prized for "
            "its readable syntax. It supports multiple paradigms: procedural, "
            "object-oriented, and functional. Indentation defines code blocks."
        ),
        "tags": ["python", "programming", "language"],
    },
    {
        "id": 2,
        "title": "Machine Learning Overview",
        "content": (
            "Machine learning (ML) is a branch of AI where systems learn patterns "
            "from data. Common algorithms include linear regression, decision trees, "
            "random forests, SVMs, and neural networks. ML tasks fall into supervised, "
            "unsupervised, and reinforcement learning."
        ),
        "tags": ["machine learning", "AI", "algorithms", "data"],
    },
    {
        "id": 3,
        "title": "REST APIs",
        "content": (
            "REST (Representational State Transfer) is an architectural style for "
            "web services. RESTful APIs are stateless and use HTTP methods: GET "
            "(read), POST (create), PUT (update), DELETE (remove). Responses are "
            "typically JSON or XML."
        ),
        "tags": ["API", "REST", "HTTP", "web", "JSON"],
    },
    {
        "id": 4,
        "title": "Docker and Containers",
        "content": (
            "Docker packages an application and its dependencies into a container — "
            "a lightweight, portable unit. Key concepts: Dockerfile (build instructions), "
            "image (template), container (running instance), docker-compose (multi-container "
            "apps). Containers ensure 'works on my machine' consistency."
        ),
        "tags": ["docker", "containers", "devops", "deployment", "infrastructure"],
    },
    {
        "id": 5,
        "title": "Neural Networks and Deep Learning",
        "content": (
            "Neural networks are layered systems of nodes inspired by the brain. "
            "Deep learning uses many layers to learn hierarchical features. "
            "CNNs excel at images, RNNs/LSTMs at sequences, and Transformers "
            "(the basis of GPT, BERT, Claude) at natural language."
        ),
        "tags": ["neural networks", "deep learning", "AI", "transformers", "NLP"],
    },
    {
        "id": 6,
        "title": "Vector Databases",
        "content": (
            "Vector databases store high-dimensional embeddings and support fast "
            "approximate nearest-neighbour (ANN) search. Examples: Pinecone, Weaviate, "
            "Qdrant, pgvector. They are essential infrastructure for RAG pipelines."
        ),
        "tags": ["vector database", "embeddings", "RAG", "search", "AI"],
    },
]


# ── Retriever ─────────────────────────────────────────────────────────────────

def retrieve(query: str, top_k: int = 2) -> list[dict]:
    """
    Keyword-overlap retriever.
    Each document gets a score equal to the number of query words that
    appear anywhere in its text + a bonus for tag matches.
    """
    query_tokens = set(query.lower().split())
    scored = []

    for doc in KNOWLEDGE_BASE:
        haystack = f"{doc['title']} {doc['content']} {' '.join(doc['tags'])}".lower()
        overlap = sum(1 for tok in query_tokens if tok in haystack)
        tag_bonus = sum(0.5 for tag in doc["tags"] if tag in query.lower())
        score = overlap + tag_bonus
        scored.append((score, doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    # Only return docs with at least some relevance
    return [doc for score, doc in scored[:top_k] if score > 0]


# ── RAG pipeline ──────────────────────────────────────────────────────────────

def rag_query(question: str) -> dict:
    client = anthropic.Anthropic()

    print("=== Pattern 6: RAG-Style Query ===")
    print(f"Question: {question}\n")

    # Step 1 – Retrieve
    docs = retrieve(question)
    if docs:
        print(f"Retrieved {len(docs)} document(s):")
        for d in docs:
            print(f"  [{d['id']}] {d['title']}")
    else:
        print("No relevant docs found — falling back to model's parametric knowledge.")
    print()

    # Step 2 – Build augmented context
    if docs:
        context_block = "\n\n".join(
            f"--- Document: {d['title']} ---\n{d['content']}" for d in docs
        )
        system_prompt = (
            "You are a knowledgeable assistant. Answer the user's question using "
            "the provided documents as your primary source. If the documents are "
            "insufficient, supplement with your own knowledge but say so."
        )
        user_content = (
            f"Retrieved context:\n\n{context_block}\n\n"
            f"Question: {question}"
        )
    else:
        system_prompt = "You are a helpful assistant."
        user_content = question

    # Step 3 – Augmented LLM call
    response = client.messages.create(
        model=MODEL,
        max_tokens=512,
        system=system_prompt,
        messages=[{"role": "user", "content": user_content}],
    )

    answer = response.content[0].text
    print(f"Answer:\n{answer}")

    return {
        "question": question,
        "retrieved": [d["title"] for d in docs],
        "answer": answer,
    }


def rag_style_example():
    questions = [
        "How does Docker help with software deployment?",
        "What is the relationship between neural networks and transformers?",
        "What HTTP methods does a REST API use?",
    ]
    for q in questions:
        rag_query(q)
        print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    rag_style_example()