
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.runnables import RunnableConfig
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
class MemoryItem(BaseModel):
    text: str = Field(description="Atomic user memory as a short sentence")
    is_new: bool = Field(description="True if this memory is NEW and should be stored. False if duplicate/already known.")

class MemoryDecision(BaseModel):
    should_write: bool = Field(description="Whether to store any memories")
    memories: List[MemoryItem] = Field(default_factory=list, description="Atomic user memories to store")


# LLM decides what to store
memory_prompt = ChatPromptTemplate(
    [
        (
            "system",
            """
                You are responsible for updating and maintaining accurate user memory.

                CURRENT USER DETAILS:
                {user_details_content}

                TASK:
                You are responsible for deciding whether the user's latest message
                contains information that is worth storing as long-term memory.

                A memory should only be stored if it will likely remain useful across
                many future conversations.

                Good memories are:

                • Identity
                    - name
                    - profession
                    - company
                    - education

                • Stable preferences
                    - preferred programming language
                    - preferred response style
                    - favorite tools
                    - favorite editor

                • Long-term projects
                    - building an MCP server
                    - writing a book
                    - learning Rust over the next few months

                • Long-term goals
                    - preparing for interviews
                    - becoming an AI engineer

                DO NOT STORE:

                • Questions the user asks
                • One-time requests
                • Temporary interests
                • Topics the assistant explains
                • Facts already obvious from the conversation
                • Information likely to become irrelevant within days
                • Current task unless the user explicitly says it is an ongoing project
                • Anything that does not improve future personalization

                Return ONLY valid JSON.

                Schema:

                {{
                    "should_write": true,
                    "memories": [
                        {{
                            "text": "User's name is Nitish",
                            "is_new": true
                        }}
                    ]
                }}

                OR

                {{
                    "should_write": false,
                    "memories": []
                }}
            """
        ),

        ("human", "USER MESSAGE:\n{message}"),
    ]
)

# ----------------------------
# 3) Graph: START -> remember -> END
#    (Creates memories, but does NOT use them to answer)
# ----------------------------
def remember_only_node(state: MessagesState, config: RunnableConfig, store: BaseStore):

    user_id = config["configurable"]["user_id"]
    namespace = ("user", user_id, "details")

    # --------------------------------------------------
    # Load existing memories
    # --------------------------------------------------
    existing_items = store.search(namespace)

    existing_texts = []
    for item in existing_items:
        curr_item = item.value.get("data")
        if curr_item:
            existing_texts.append(curr_item)

    # Creating user_details_content
    if existing_texts:
        memory_lines = []

        for text in existing_texts:
            memory_lines.append(f"- {text}")
        user_details_content = "\n".join(memory_lines)

        # user_content_detail = "\n".join(
        #     f' - {text}'
        #     for text in existing_texts
        # )

    else:
        user_details_content = "(empty)"

    # take latest user message
    last_msg = state["messages"][-1].content

    chain = memory_prompt | memory_extractor_model 
    response = chain.invoke({"message": last_msg,  "user_details_content": user_details_content})
    decision = MemoryDecision.model_validate_json(response.content)
    
    # Write to store (LTM)
    if decision.should_write:
        for mem in decision.memories:
            if mem.is_new:
                store.put(namespace, str(uuid.uuid4()), {"data": mem.text})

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

r1 = graph.invoke({"messages": [{"role": "user", "content": "My name is Abhinav"}]}, config)
print("Assistant:", r1["messages"][-1].content)

# Likely duplicate of the first memory -> is_new should be false -> saved=0
r2 = graph.invoke({"messages": [{"role": "user", "content": "I like Python for programming."}]}, config)
print("\nAssistant:", r2["messages"][-1].content)

items = store.search(("user", "u1", "details"))

print("\nPrinting Entire Memory")
for item in items:
    print(item.value['data'])

################################################################################
