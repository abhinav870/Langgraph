from langgraph.graph import StateGraph, START, MessagesState, END
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.memory import InMemorySaver
from langchain.messages import RemoveMessage
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="conversational",
    max_new_tokens=200,
    temperature=0.3
)

model = ChatHuggingFace(llm=llm)

def chat(state: MessagesState):
    response = model.invoke(state["messages"])
    return {"messages": [response]} # Reducer function is being used which appends the current response to the entire conversation history

def delete_old_messages(state: MessagesState):
    msgs = state["messages"]

    # if more than 10 messages, delete the earliest 6
    if len(msgs) > 10:

        msgs_to_remove = msgs[:6] # First 6 msgs to be removed
        
        '''
        1) RemoveMessage marks the messages (by their IDs) that should be deleted.
        2) Langgraph internally invokes the add_messages reducer function which processes these RemoveMessage objects
        and finally removes the corresponding messages from the state.
        '''
        return {"messages": [RemoveMessage(id=m.id) for m in msgs_to_remove]}
        

    return {} # if len(msgs) < 10, then no need to update the state

builder = StateGraph(MessagesState)
builder.add_node("chat", chat)
builder.add_node("cleanup", delete_old_messages)

builder.add_edge(START, "chat")
builder.add_edge("chat", "cleanup")   # run deletion after each response
builder.add_edge("cleanup", END)

graph = builder.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "t1"}}

# Run multiple turns
res1 = graph.invoke({"messages": [{"role": "user", "content": "Hi, I'm Nitish"}]}, config)
res2 = graph.invoke({"messages": [{"role": "user", "content": "Tell me about LangGraph"}]}, config)
res3 = graph.invoke({"messages": [{"role": "user", "content": "Now explain checkpointers"}]}, config)
res4 = graph.invoke({"messages": [{"role": "user", "content": "What is Langchain"}]}, config)
res5 = graph.invoke({"messages": [{"role": "user", "content": "What is Quantum Mechanics"}]}, config)
res6 = graph.invoke({"messages": [{"role": "user", "content": "What is Gen AI"}]}, config)
res7 = graph.invoke({"messages": [{"role": "user", "content": "What is my name"}]}, config)

snap = graph.get_state(config)
print("Stored messages after cleanup:", len(snap.values["messages"]))



'''
State looks like this:

[
    HumanMessage("Hi, I'm Nitish"),
    AIMessage("Hello Nitish!"),
    HumanMessage("Tell me about LangGraph"),
    AIMessage("LangGraph is...")
]

'''