from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from langchain_core.prompts import PromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

from typing import TypedDict
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    max_new_tokens = 200,
    temperature=0.5
)

model = ChatHuggingFace(llm=llm)

prompt_generate_joke = PromptTemplate(

    template = '''
        You are a professional joke generator.
        Generate a joke on the topic {topic}
        ''',
    input_variables = ['topic']
)

prompt_generate_explanation = PromptTemplate(

    template = '''
        You are a professional joke explanator
        Write an explanation for the joke - {joke}
        ''',
    input_variables = ['joke']
)

class JokeState(TypedDict):

    topic: str
    joke: str
    explanation: str

def generate_joke(state: JokeState):

    topic = state['topic']
    chain = prompt_generate_joke | model
    result = chain.invoke({'topic': topic})

    return {'joke': result.content}

def generate_explanation(state: JokeState):

    joke = state['joke']
    chain = prompt_generate_explanation | model
    result = chain.invoke({'joke': joke})

    return {'explanation': result.content}

graph = StateGraph(JokeState)

graph.add_node('generate_joke', generate_joke)
graph.add_node('generate_explanation', generate_explanation)

graph.add_edge(START, 'generate_joke')
graph.add_edge('generate_joke', 'generate_explanation')
graph.add_edge('generate_explanation', END)

checkpointer = InMemorySaver()
workflow = graph.compile(checkpointer=checkpointer)

# Config-1:
config1 = {"configurable": {"thread_id": "1"}}
workflow.invoke({'topic':'pizza'}, config=config1)

current_state_1 = workflow.get_state(config1)
print(list(workflow.get_state_history(config1)))

# Config-2:
config2 = {"configurable": {"thread_id": "2"}}
workflow.invoke({'topic':'pasta'}, config=config2)

# Time Travel [Using thread_id and checkpoint_id]
workflow.get_state({"configurable": {"thread_id": "1", "checkpoint_id": "1f06cc6e-7232-6cb1-8000-f71609e6cec5"}}) # Go to that particular node
workflow.invoke(None, {"configurable": {"thread_id": "1", "checkpoint_id": "1f06cc6e-7232-6cb1-8000-f71609e6cec5"}}) # Now pass none as the first argument and it will resume the execution from the above node
list(workflow.get_state_history(config1)) # Now we will see 2 additional state objects [1 bcoz of time travel and 1 bcoz of resuming the flow from that node]

# Updating State
workflow.update_state({"configurable": {"thread_id": "1", "checkpoint_id": "1f06cc6e-7232-6cb1-8000-f71609e6cec5", "checkpoint_ns": ""}}, {'topic':'samosa'}) # Go to the node, using thread_id and checkpoint_id. Modiify the state as well
list(workflow.get_state_history(config1)) # In the state history, we will see 1 more state object

workflow.invoke(None, {"configurable": {"thread_id": "1", "checkpoint_id": "1f06cc72-ca16-6359-8001-7eea05e07dd2"}}) # Now execute the graph from above using the abovr checkpoint_id
list(workflow.get_state_history(config1)) # In the state history we will see additional objects now

