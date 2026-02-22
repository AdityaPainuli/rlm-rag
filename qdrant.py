import json
import os
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance, PointStruct
from openai import OpenAI
from dotenv import load_dotenv
from qdrant_client.http.models import Filter, FieldCondition, MatchValue


load_dotenv()

QDRANT_COLLECTION = "chatty-insights-ttyd"
VECTOR_SIZE = 1536
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

qdrant = QdrantClient(url=os.getenv("QDRANT_URL"), timeout=60.0)
openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def qdrant_rag_search(query: str, study_id: str, top_k: int = 5):
    """
    Perform a RAG-style search on Qdrant for a specific study_id.
    Returns top_k most relevant chunks.
    """
    embedding_response = openai.embeddings.create(
        model="text-embedding-3-small", input=query
    )
    query_vector = embedding_response.data[0].embedding

    study_filter = Filter(
        must=[FieldCondition(key="study_id", match=MatchValue(value=study_id))]
    )

    results = qdrant.query_points(
        collection_name=QDRANT_COLLECTION,
        query=query_vector,
        query_filter=study_filter,
        limit=top_k,
        with_payload=True,
    )

    top_chunks = []
    for hit in results.points:
        top_chunks.append(
            {
                "score": hit.score,
                "point_id": hit.id,
                "study_id": hit.payload.get("study_id"),
                "interview_id": hit.payload.get("interview_id"),
                "chunk_index": hit.payload.get("chunk_index"),
                "content": hit.payload.get("content"),
            }
        )

    return top_chunks


def rag_query_with_answer(
    query: str, study_id: str, top_k: int = 8, max_context_length: int = 3000
):
    """
    Perform a RAG-style search and return:
    - top_chunks: list of relevant chunks with metadata
    - context: concatenated text with interview_id references
    - answer: GPT-generated answer using the chunks as context
    """
    # --- Step 1: Get top relevant chunks from Qdrant ---
    top_chunks = qdrant_rag_search(query, study_id, top_k=top_k)

    with open("rag_search_results.json", "w", encoding="utf-8") as f:
        json.dump(top_chunks, f, indent=2, ensure_ascii=False)

    # --- Step 2: Build context from chunks with interview_id ---
    context_text = ""
    for chunk in top_chunks:
        chunk_text = f"{{{{{chunk['interview_id']}}}}} {chunk['content']}"
        if len(context_text) + len(chunk_text) + 2 > max_context_length:
            break
        context_text += chunk_text + "\n\n"

    base_system_message = (
        "You are a friendly, knowledgeable assistant helping the user explore their study data.\n"
        "Think of this as an ongoing chat, not a one-off answer.\n"
        "Always pay attention to what the user asked earlier in the conversation.\n"
        "Respond in a natural, conversational way while still being accurate and clear.\n"
        "When useful, you can summarize or organize information with short bullet points or simple tables, "
        "but avoid sounding like a formal report unless the user explicitly asks.\n"
        "Prioritize the provided report as the main source of truth. "
        "If the report contains the answer, use it. "
        "If not, use the study guide or other sources.\n"
        "\n"
        "VERY IMPORTANT:\n"
        "- Each source result includes an `interview_id`.\n"
        "- When citing evidence or quoting, always include the `interview_id` so the user can trace back to the exact interview.\n"
        "- Format every interview_id inside double curly braces like this: {{12345}} with NO extra words, labels, or punctuation.\n"
        "- NEVER show or mention file IDs like `file-xxxx`. Only use `interview_id`.\n"
        "- When summarizing multiple sources, list each unique interview_id next to the supporting quote or insight in the same {{id}} format.\n"
        "- If there are multiple interview_ids for a point, separate them with commas like {{12345}}, {{67890}}.\n"
    )

    # --- Step 3: Use GPT to answer the query based on context ---
    prompt = f"""
        {base_system_message}

        Context:
        {context_text}

        Question: {query}

        Answer:
        """

    response = openai.chat.completions.create(
        model="gpt-5", messages=[{"role": "user", "content": prompt}], temperature=0
    )

    answer = response.choices[0].message.content.strip()

    return {"top_chunks": top_chunks, "context": context_text, "answer": answer}
