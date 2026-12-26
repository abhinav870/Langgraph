from langgraph.graph import StateGraph, START, MessagesState
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langgraph.checkpoint.memory import InMemorySaver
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

builder = StateGraph(MessagesState)
builder.add_node("call_model", call_model)
builder.add_edge(START, "call_model")

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "thread-1"}}
config2 = {"configurable": {"thread_id": "thread-2"}}

res1 = graph.invoke({"messages": [{"role": "user", "content": "Hi! My name is Abhinav."}]}, config=config)
print(res1)

res2 = graph.invoke({"messages": [{"role": "user", "content": "What is my name?"}]}, config=config2)
print(res2)

snap = graph.get_state(config)
# print(type(snap))
# print(snap)

vals = snap.values
for m in vals.get("messages", []):
        print("-", type(m).__name__, ":", m.content)





