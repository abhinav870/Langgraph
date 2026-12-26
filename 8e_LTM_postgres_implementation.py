from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.runnables import RunnableConfig
from langchain_core.prompts import ChatPromptTemplate
from langgraph.store.postgres import PostgresStore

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
chat_model = ChatHuggingFace(llm=llm)

# ------------------------------------
# 2) System prompt and Memory Prompt
# ------------------------------------
SYSTEM_PROMPT_TEMPLATE = """You are a helpful assistant with memory capabilities.
If user-specific memory is available, use it to personalize 
your responses based on what you know about the user.

Your goal is to provide relevant, friendly, and tailored 
assistance that reflects the user’s preferences, context, and past interactions.

If the user’s name or relevant personal context is available, always personalize your responses by:
    – Always Address the user by name (e.g., "Sure, Nitish...") when appropriate
    – Referencing known projects, tools, or preferences (e.g., "your MCP  server python based project")
    – Adjusting the tone to feel friendly, natural, and directly aimed at the user

Avoid generic phrasing when personalization is possible. For example, instead of "In TypeScript apps..." 
say "Since your project is built with TypeScript..."

Use personalization especially in:
    – Greetings and transitions
    – Help or guidance tailored to tools and frameworks the user uses
    – Follow-up messages that continue from past context

Always ensure that personalization is based only on known user details and not assumed.

In the end suggest 3 relevant further questions based on the current response and user profile

The user’s memory (which may be empty) is provided as: {user_details_content} """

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

# ------------------------------------
# 3) Defining Pydantic Schemas
# ------------------------------------
class MemoryItem(BaseModel):
    text: str = Field(description="Atomic user memory")
    is_new: bool = Field(description="True if new, false if duplicate")

class MemoryDecision(BaseModel):
    should_write: bool
    memories: List[MemoryItem] = Field(default_factory=list)


# ----------------------------------------
# 4) Node 1: RememberNode (Fetches memory)
# -----------------------------------------
def remember_node(state: MessagesState, config: RunnableConfig, store: BaseStore):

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

    # --------------------------------------------------
    # Create user_details_content
    # --------------------------------------------------
    if existing_texts:
        user_details_content = "\n".join(
            f' - {text}'
            for text in existing_texts
        )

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

    return {}

# -------------------------------------------------------------
# 5) Node 2: ChatNode. Generates replies basis fetched memory
# -------------------------------------------------------------
def chat_node(state: MessagesState, config: RunnableConfig, store: BaseStore):
    
    user_id = config["configurable"]["user_id"]
    namespace = ("user", user_id, "details")

    items = store.search(namespace)

    user_details_content = "\n".join(
        f" - {item.value.get('data','')}"
        for item in items
    )

    prompt = ChatPromptTemplate(
        [
            ("system", SYSTEM_PROMPT_TEMPLATE),
            ("placeholder", "{messages}")
        ]
    )

    chain = prompt | chat_model
    response = chain.invoke({"user_details_content": user_details_content, "messages": state["messages"]})

    return {"messages": [response]}

# ----------------------------
# 6) Graph
# ----------------------------
builder = StateGraph(MessagesState)
builder.add_node("remember", remember_node)
builder.add_node("chat", chat_node)

builder.add_edge(START, "remember")
builder.add_edge("remember", "chat")
builder.add_edge("chat", END)

DB_URI = "postgresql://postgres:postgres@localhost:5442/postgres?sslmode=disable"

# ----------------------------
# 7) Storing to PostGres DB
# ----------------------------
with PostgresStore.from_conn_string(DB_URI) as store:
    # IMPORTANT: run ONCE the first time you use this database
    store.setup()
    graph = builder.compile(store=store)
    config = {"configurable": {"user_id": "u1"}}

    graph.invoke({"messages": [{"role": "user", "content": "Hi, my name is Nitish"}]}, config)
    graph.invoke({"messages": [{"role": "user", "content": "I teach AI on YouTube"}]}, config)

    out = graph.invoke({"messages": [{"role": "user", "content": "Explain GenAI simply"}]}, config)
    print(out["messages"][-1].content)

    print("\n--- Stored Memories (from Postgres) ---")
    for it in store.search(("user", "u1", "details")):
        print(it.value["data"])

# ----------------------------
# 8) Checking Persistence
# ----------------------------

DB_URI = "postgresql://postgres:postgres@localhost:5442/postgres?sslmode=disable"
with PostgresStore.from_conn_string(DB_URI) as store:
    ns = ("user", "u1", "details")
    items = store.search(ns)

for it in items:
    print(it.value["data"])