from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal

class QuadState(TypedDict):
    a: int
    b: int
    c: int

    equation: str
    discriminant: float
    result: str

def show_equation(state: QuadState):
    a = state['a']
    b = state['b']
    c = state['c']

    equation = f"{a}x**2 + {b}x + {c}"
    return {'equation':equation}

def calculate_discriminant(state: QuadState):
    a = state['a']
    b = state['b']
    c = state['c']

    discriminant = b**2 - 4*a*c
    return {'discriminant':discriminant}

def no_real_roots(state: QuadState):
    
    result = f''
    if state['discriminant'] < 0:
        result = 'No real roots'
    return {'result':result}

def real_distinct_roots(state: QuadState):
    a = state['a']
    b = state['b']
    c = state['c']

    discriminant = b**2 - 4*a*c

    root1 = (-b + discriminant)/(2*a)
    root2 = (-b - discriminant)/(2*a)

    return {'result': f'Distinct real roots are {root1} and {root2}'}

def real_repeated_roots(state: QuadState):
    
    a = state['a']
    b = state['b']

    root = (-b)/(2*a)
    return {'result':f'Only real repeating root is {root}'}

def check_condition(state: QuadState):
    
    discriminant = state['discriminant']

    if discriminant >0:
        return 'real_distinct_roots'
    
    elif discriminant <0:
        return 'no_real_roots'

    else:
        return 'real_repeated_roots'

# Create nodes 
graph = StateGraph(QuadState)

graph.add_node('show_equation',show_equation)
graph.add_node('calculate_discriminant',calculate_discriminant)
graph.add_node('no_real_roots',no_real_roots)
graph.add_node('real_distinct_roots',real_distinct_roots)
graph.add_node('real_repeated_roots',real_repeated_roots)


# Create edges
graph.add_edge(START,'show_equation')
graph.add_edge('show_equation','calculate_discriminant')
graph.add_conditional_edges('calculate_discriminant',check_condition) # check_condition will return the name of the corresponding function basis the D value
graph.add_edge('no_real_roots',END)
graph.add_edge('real_distinct_roots',END)
graph.add_edge('real_repeated_roots',END)

# Create workflow
workflow = graph.compile()

# Print results
initial_state = {
    'a': 2, 
    'b': 4,
    'c': 2
}

final_state = workflow.invoke(initial_state)
print(final_state)


