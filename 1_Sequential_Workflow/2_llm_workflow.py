from langgraph.graph import StateGraph, START, END
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from typing import TypedDict
from dotenv import load_dotenv

load_dotenv()

# 1_a) Load ChatModel from Huggingface
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    max_new_tokens=200,
    temperature=0.3
)

# 1_b) Convert to chat model
model = ChatHuggingFace(llm=llm)

# 2) create a state

class LLMState(TypedDict):

    question: str
    answer: str

def llm_qa(state: LLMState) -> LLMState:

    # extract the question from state
    question = state['question']

    # form a prompt
    prompt = f'Answer the following question {question}'

    # ask that question to the LLM
    answer = model.invoke(prompt).content

    # update the answer in the state
    state['answer'] = answer

    return state

# create our graph

graph = StateGraph(LLMState)

# add nodes
graph.add_node('llm_qa', llm_qa)

# add edges
graph.add_edge(START, 'llm_qa')
graph.add_edge('llm_qa', END)

# compile
workflow = graph.compile()

# execute
intial_state = {'question': 'How far is moon from the earth?'}
final_state = workflow.invoke(intial_state)
print(final_state['answer'])

"""

INTERNAL IMPLEMENTATION DETAILS:

1) graph = StateGraph(LLMState)

    Internally:
        Creates a container like:
        nodes = {}
        edges = {}
        state_schema = LLMState

    👉 Purpose: Define structure + memory format


2) graph.add_node('llm_qa', llm_qa)
    
    Internally:
        Stores mapping:
        nodes = {
            'llm_qa': llm_qa
        }

    --> When "llm_qa" runs → call this function

3)  graph.add_edge(START, 'llm_qa')
    graph.add_edge('llm_qa', END)

    Internally (Adjacency List):
        edges = {
            "__start__": ["llm_qa"],
            "llm_qa": ["__end__"]
        }

        👉 Meaning:

        After START → go to llm_qa
        After llm_qa → go to END

    --> Edges tell after this node finishes ==> go to this node 

4) workflow = graph.compile()

    It does 4 things:

    (a) Validates the graph: 
        --> Checks if all defined nodes exist or not
        --> Checks if all edges are valid or not
        --> START --> END reachable or not?

    (b) Freezes graph structure
    
    (c) Build execution engine:
        workflow = Runner(nodes=nodes,edges=edges)
    
    (d) Prepare execution loop:
        --> current_node = START
        --> follow edges step-by-step

5) final_state = workflow.invoke(initial_state)

    Step-1: Initialize the state
        state = {'question': 'How far is moon from the earth?'}
    
    Step-2: START node
        current_node = START

    Step-3: Move to next node
        START → ['llm_qa']
    
    Step-4: Execute the node
        llm_qa(state)
    
    Step-5: Internally this happens:
        question = state['question']
        prompt = ...
        answer = model.invoke(...).content
        state['answer'] = answer
        return state

    Step-6: Update the state
        state = {
        'question': ...,
        'answer': ...
        }

    Now, move to the next nodes till encounter END   

"""