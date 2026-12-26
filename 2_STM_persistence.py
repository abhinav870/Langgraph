from langgraph.graph import StateGraph, START, MessagesState
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langgraph.checkpoint.postgres import PostgresSaver
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="conversational",
    max_new_tokens=200,
    temperature=0.3
)

model = ChatHuggingFace(llm=llm)

def call_model(state: MessagesState):
    response = model.invoke(state["messages"])
    return {"messages": [response]}

# Build graph
builder = StateGraph(MessagesState)
builder.add_node("call_model", call_model)
builder.add_edge(START, "call_model")

# Connect to PostgreSQL.
DB_URI = "postgresql://postgres:postgres@localhost:5442/postgres" 

'''
Creating checkpointer using PostgresSaver which knows the following:
    (i)   Save graph state
    (ii)  Load graph state
    (iii) Restore previous checkpoints
'''
with PostgresSaver.from_conn_string(DB_URI) as checkpointer: # Connect to PostgreSaver and create a checkpointer object
    
    # Run ONCE (creates tables)
    checkpointer.setup() # This creates LangGraph's checkpoint tables inside PostgreSQL consisting of checkpoints, writes and metadata
    graph = builder.compile(checkpointer=checkpointer)

    # Thread 1 (remembers)
    config1 = {"configurable": {"thread_id": "thread-1"}}
    graph.invoke({"messages": [{"role": "user", "content": "Hi, my name is Abhinav"}]}, config1)

    out1 = graph.invoke({"messages": [{"role": "user", "content": "What is my name?"}]}, config1)
    print("Thread-1:", out1["messages"][-1].content)

'''
Combined State:
[
    HumanMessage("Hi, my name is Abhinav"),
    AIMessage("Nice to meet you Abhinav."),
    HumanMessage("What is my name?")
]

Model Response:
"Your name is Abhinav."
'''

# Create a new checkpointer 
with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    
    # Run ONCE (creates tables)
    checkpointer.setup()
    graph = builder.compile(checkpointer=checkpointer)

    # Thread 2 (fresh)
    config2 = {"configurable": {"thread_id": "thread-2"}}

    out2 = graph.invoke({"messages": [{"role": "user", "content": "What is my name?"}]}, config2)
    print("Thread-2:", out2["messages"][-1].content)

'''
Combined State:
[
    HumanMessage("What is my name?")
]

Model Response:
"I don't know your name."
'''

######################################################################################

'''
thread-1
---------
Hi, my name is Abhinav
Nice to meet you
What is my name?
Your name is Abhinav

thread-2
---------
What is my name?
I don't know
'''

######################################################################################
# Fetching the stored data from PostgreSQL DB

DB_URI = "postgresql://postgres:postgres@localhost:5442/postgres"
config1 = {"configurable": {"thread_id": "thread-1"}}

with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    graph = builder.compile(checkpointer=checkpointer) 

    '''
    The snapshot contains many things.

    snap
    ├── values
    │   └── messages
    ├── metadata
    └── next
    '''
    snap = graph.get_state(config1)  # <-- pulls from Postgres 
    msgs = snap.values.get("messages", [])

    print("Last message:", msgs[-1].content if msgs else None)