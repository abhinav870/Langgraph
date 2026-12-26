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

# Thread-1
config1 = {"configurable": {"thread_id": "1"}}
workflow.invoke({'topic':'pizza'}, config=config1)

print(f'Printing Thread-1')
print(workflow.get_state(config1).values)

print(f'Printing Thread-1 History')
print(list(workflow.get_state_history(config1)))

# Thread-2:
config2 = {"configurable": {"thread_id": "2"}}
workflow.invoke({'topic':'pizza'}, config=config2)

print(f'Printing Thread-2')
print(workflow.get_state(config2).values)

print(f'Printing Thread-2 History')
print(list(workflow.get_state_history(config2)))