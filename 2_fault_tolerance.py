from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

# ---------------- STATE ----------------
class MyState(TypedDict):
    count: int

# ---------------- EXTERNAL FAILURE TRACKER ----------------
# This simulates persistence outside LangGraph (like DB / logs)
already_crashed = {"flag": False}

# ---------------- NODES ----------------
def step_1(state: MyState):
    print("Running Step 1")
    return {"count": state["count"] + 1}

def step_2(state: MyState):
    print("Running Step 2")

    # Simulate crash ONLY ONCE
    if state["count"] == 1 and not already_crashed["flag"]:
        already_crashed["flag"] = True
        print("💥 Simulating crash...")
        raise Exception("Crash in Step 2!")

    return {"count": state["count"] + 1}

def step_3(state: MyState):
    print("Running Step 3")
    return {"count": state["count"] + 1}

# ---------------- GRAPH BUILD ----------------
graph = StateGraph(MyState)

graph.add_node("step_1", step_1)
graph.add_node("step_2", step_2)
graph.add_node("step_3", step_3)

graph.add_edge(START, "step_1")
graph.add_edge("step_1", "step_2")
graph.add_edge("step_2", "step_3")
graph.add_edge("step_3", END)

# ---------------- CHECKPOINTER ---------------
checkpointer = MemorySaver()
workflow = graph.compile(checkpointer=checkpointer)

# ---------------- CONFIG ----------------
config = {"configurable": {"thread_id": "demo"}}

# ---------------- FIRST RUN (WILL CRASH) ----------------
print("\n--- FIRST RUN ---\n")

try:
    workflow.invoke({"count": 0}, config=config)
except Exception as e:
    print(f"Caught error: {e}")

# ---------------- RESUME RUN ----------------
print("\n--- RESUMING WORKFLOW ---\n")

result = workflow.invoke(None, config=config) # We pass None and the same config to resume our workflow
print("\nFinal Result:", result)