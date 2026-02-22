from typing import TypedDict, List
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import StateGraph, END

from qdrant import qdrant_rag_search


embeddings = OpenAIEmbeddings()


class RAGState(TypedDict):
    question: str
    study_id: str
    sub_queries: List[str]
    retrieved_docs: List[str]
    answer: str
    missing_info: bool
    iteration: int


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


def fake_reteriever(query: str):
    return [f"Relevant context about: {query}"]


# Node Planner
def planner(state: RAGState):
    print("\n" + "=" * 60)
    print(f"Planner | Iteration: {state['iteration']}")

    if state["iteration"] == 0:
        prompt = f"""
        Rewrite the user's question into 2 search queries
        optimized for semantic retrieval over interview transcripts.

        Question:
        {state['question']}
        """

        res = llm.invoke(prompt)
        sub_queries = [q.strip("- ") for q in res.content.split("\n") if q.strip()]

    else:
        prompt = f"""
        The answer may be incomplete.
        Generate 1-2 follow-up search queries to improve coverage.

        Answer:
        {state['answer']}
        """

        res = llm.invoke(prompt)
        sub_queries = [q.strip("- ") for q in res.content.split("\n") if q.strip()]

    print("Generated sub queries:")
    for q in sub_queries:
        print(f" -> {q}")

    return {"sub_queries": sub_queries}


def retriever(state: RAGState):
    print(f"Retriever | Iteration: {state["iteration"]}")
    docs = []

    k = 4 + state["iteration"]

    for q in state["sub_queries"]:
        print(f"Searching for {q}")
        chunks = qdrant_rag_search(q, study_id=state["study_id"], top_k=k)
        print(f"Retrieved {len(chunks)} chunks")

        for chunk in chunks:
            docs.append(f"{{{{{chunk['interview_id']}}}}} {chunk['content']}")

    docs = list(set(docs))
    print(f"Total unique docs: {len(docs)}")

    return {"retrieved_docs": list(set(docs))}


def reasoner(state: RAGState):
    print(f"\n REASONER | Iteration: {state['iteration']}")
    context = "\n\n".join(state["retrieved_docs"])

    prompt = f"""
    You are a helpful assistant answering questions using study interview data.

    Context:
    {context}

    Question: {state["question"]}

    Answer conversationally and cite interview_id using {{id}} format.
    """

    res = llm.invoke(prompt)
    print("Generated answer Preview:")
    print(res.content[:300] + "...")
    return {"answer": res.content}


def critic(state: RAGState):
    print(f"\n🧪 CRITIC | Iteration: {state['iteration']}")

    prompt = f"""
    Evaluate if the answer has enough coverage of different interviews.

    If the answer is based on limited evidence or lacks diversity,
    respond YES. Otherwise NO.

    Answer:
    {state['answer']}
    """

    res = llm.invoke(prompt)
    missing = "YES" in res.content.upper()

    print(f"Critic decision: {'MISSING INFO → Loop' if missing else 'GOOD → Stop'}")

    return {"missing_info": missing, "iteration": state["iteration"] + 1}


# Recursion controller.
def should_continue(state: RAGState):
    decision = (
        "planner" if state["missing_info"] and state["iteration"] < 3 else "final"
    )

    print(f"\n🔁 LOOP DECISION → {decision.upper()}")

    return decision


graph = StateGraph(RAGState)

graph.add_node("planner", planner)
graph.add_node("retriever", retriever)
graph.add_node("reasoner", reasoner)
graph.add_node("critic", critic)

graph.set_entry_point("planner")

graph.add_edge("planner", "retriever")
graph.add_edge("retriever", "reasoner")
graph.add_edge("reasoner", "critic")

graph.add_conditional_edges(
    "critic", should_continue, {"planner": "planner", "final": END}
)

app = graph.compile()

result = app.invoke(
    {
        "question": "What's people initial reaction on limited time offering chicken sandwich at Chick-Fil-A ?",
        "sub_queries": [],
        "retrieved_docs": [],
        "answer": "",
        "missing_info": True,
        "iteration": 0,
        "study_id": "cmeh4qxxm002201fngv470c77",
    }
)

print(result["answer"])
