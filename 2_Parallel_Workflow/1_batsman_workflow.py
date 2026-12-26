from langgraph.graph import StateGraph, START, END
from typing import TypedDict

class BatsmanState(TypedDict):

    runs:int
    balls:int
    fours:int
    sixes:int

    sr:float
    bpb:float
    boundary_pct:float
    summary:str

def calculate_sr(state: BatsmanState):
    
    runs = state['runs']
    balls = state['balls']
    sr = (runs/balls)*100

    return {'sr':sr}

def calculate_bpb(state: BatsmanState):
    
    fours = state['fours']
    sixes = state['sixes']
    balls = state['balls']
    bpb = balls/(fours+sixes)

    return {'bpb':bpb}

def calculate_boundary_pct(state: BatsmanState):
    
    runs_fours = state['fours']*4
    runs_sixes = state['sixes']*6
    runs = state['runs']
    boundary_pct = ((runs_fours+runs_sixes)/runs)*100

    return {'boundary_pct':boundary_pct}

def calculate_summary(state: BatsmanState):
    
    summary = f"""
        Strike Rate - {state['sr']} \n
        Balls per boundary - {state['bpb']} \n
        Boundary percent - {state['boundary_pct']}
        """

    return {'summary':summary}

graph = StateGraph(BatsmanState)

# Create Nodes
graph.add_node('calculate_sr', calculate_sr)
graph.add_node('calculate_bps', calculate_bpb)
graph.add_node('calculate_boundary_pct', calculate_boundary_pct)
graph.add_node('calculate_summary', calculate_summary)

# Create Edges
graph.add_edge(START,'calculate_sr')
graph.add_edge(START,'calculate_bps')
graph.add_edge(START,'calculate_boundary_pct')

graph.add_edge('calculate_sr','calculate_summary')
graph.add_edge('calculate_bps','calculate_summary')
graph.add_edge('calculate_boundary_pct','calculate_summary')

graph.add_edge('calculate_summary',END)

# Workflow
workflow = graph.compile()

intial_state = {
    'runs': 100,
    'balls': 50,
    'fours': 6,
    'sixes': 4
}

final_state = workflow.invoke(intial_state)
print(final_state)


