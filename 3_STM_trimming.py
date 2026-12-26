from langgraph.graph import StateGraph, START, MessagesState
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages.utils import trim_messages, count_tokens_approximately
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="conversational",
    max_new_tokens=200,
    temperature=0.3
)

model = ChatHuggingFace(llm=llm)
MAX_TOKENS = 150

# Building graph nodes
def call_model(state: MessagesState):
    
    # Trim conversation history -> last N messages that fit within the token budget
    messages = trim_messages(
        state["messages"],
        strategy="last",                      
        token_counter=count_tokens_approximately,
        max_tokens=MAX_TOKENS
    )

    print('Current Token Count ->', count_tokens_approximately(messages=messages))

    for message in messages:
        print(message.content)

    response = model.invoke(messages)
    return {"messages": [response]}

# Build the graph
builder = StateGraph(MessagesState)
builder.add_node("call_model", call_model)
builder.add_edge(START, "call_model")

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "chat-1"}}

# Invoking-1
result = graph.invoke(
    {"messages": [{"role": "user", "content": "Hi, my name is Abhinav Garg."}]},
    config,
)

# Printing the conversation history
res1 = result["messages"][-1].content
print("#"*100)
print("Printing Result-1")
print(res1)

# Invoking-2
result = graph.invoke(
    {"messages": [{"role": "user", "content": "I am learning LangGraph. Explain about LangGraph in 8-10 lines"}]},
    config,
)

res2 = result["messages"][-1].content
print("#"*100)
print("Printing Result-2")
print(res2)

# Invoking-3 
result = graph.invoke(
    {"messages": [{"role": "user", "content": "What is my name?"}]},
    config,
)

'''
Here the LLM runs out of the context window. It then trims the last few messages to reach the 150 token limit. Hence it is unable to answer the qs and hallucinates
'''
res3 = result["messages"][-1].content
print("#"*100)
print("Printing Result-3")
print(res3)

print("\nPrinting entire conversation history\n")
# Printing all the messages in the conversation history
for item in graph.get_state({"configurable": {"thread_id": "chat-1"}}).values['messages']:
    print(item.content)
    print('-'*120)