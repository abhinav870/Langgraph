
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.runnables import RunnableConfig
# from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.store.memory import InMemoryStore
from langgraph.store.base import BaseStore

import uuid
from typing import List
from dotenv import load_dotenv
from pydantic import BaseModel, Field
load_dotenv()

# --------------------------------------------------------------------
# 1) Defining the model that decides what to remember 
# ------------------------------------------------------------------
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="conversational",
    max_new_tokens=1000,
    temperature=0.3
)

memory_extractor_model = ChatHuggingFace(llm=llm)
store = InMemoryStore()

# ------------------------------------------------------------
# 2) Defining Pydantic Schema (structured output)
# ------------------------------------------------------------
class MemoryDecision(BaseModel):
    should_write: bool = Field(description="Whether to store any memories")
    memories: List[str] = Field(default_factory=list, description="Atomic user memories to store")


# ----------------------------
# 3) Graph: START -> remember -> END
#    (Creates memories, but does NOT use them to answer)
# ----------------------------
def remember_only_node(state: MessagesState, config: RunnableConfig, store: BaseStore):

    user_id = config["configurable"]["user_id"]
    namespace = ("user", user_id, "details")

    # take latest user message
    last_msg = state["messages"][-1].content

    # LLM decides what to store
    memory_prompt = ChatPromptTemplate(
        [
            (
                "system",
                """
                Extract LONG-TERM memories from the user's message.

                Rules:
                    - Extract LONG-TERM memories from the user's message.
                    - Only store stable, user-specific info (identity, preferences, ongoing projects).
                    - Do NOT store transient info.
                    - Return should_write=false if nothing is worth storing.
                    - Each memory should be a short atomic sentence.

                Output JSON Schema:
                If memory has to be stored
                {{
                    "should_write": true,
                    "memories": [
                        "memory 1",
                        "memory 2"
                    ]
                }}

                Output JSON Schema:
                If no memory has to be stored
                {{
                    "should_write": false,
                    "memories": []
                }}
                """
            ),
                ("human", "{message}")
        ]
    )

    chain = memory_prompt | memory_extractor_model 
    response = chain.invoke({"message": last_msg})
    decision = MemoryDecision.model_validate_json(response.content)
    
    # Write to store (LTM)
    if decision.should_write:
        for mem in decision.memories:
            store.put(namespace, str(uuid.uuid4()), {"data": mem})

    # IMPORTANT: we are NOT using memory, not even responding with the LLM. We just return a fixed acknowledgement.
    return {"messages": [{"role": "assistant", "content": "Noted."}]}

builder = StateGraph(MessagesState)
builder.add_node("remember", remember_only_node)
builder.add_edge(START, "remember")
builder.add_edge("remember", END)

graph = builder.compile(store=store)

# ----------------------------
# 4) Demo
# ----------------------------
config = {"configurable": {"user_id": "u1"}}

res = graph.invoke({"messages": [{"role": "user", "content": "Hi my name is nitish"}]},config)
print("Itr-1")
print("Assistant:", res["messages"][-1].content)

res = graph.invoke({"messages": [{"role": "user", "content": "I teach AI on youtube"}]},config)
print("\nItr-2")
print("Assistant:", res["messages"][-1].content)

res = graph.invoke({"messages": [{"role": "user", "content": "My favorite programming language is Python"}]},config)
print("\nItr-3")
print("Assistant:", res["messages"][-1].content)

items = store.search(("user", "u1", "details"))

print("\nPrinting Entire Memory")
for item in items:
    print(item.value['data'])


'''

MEMORY DUPLICATION ISSUE:

User's name is Nitish.
User teaches AI on YouTube.
User's favorite programming language is Python.
User's name is Nitish.
User teaches AI on YouTube.
User's favorite programming language is Python.


'''

#############################################################################################################