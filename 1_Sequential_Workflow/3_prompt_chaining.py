from langgraph.graph import StateGraph, START, END
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from typing import TypedDict
from dotenv import load_dotenv

load_dotenv()

# 1_a) Load ChatModel from Huggingface
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    max_new_tokens=500,
    temperature=0.3
)

# 1_b) Convert to chat model
model = ChatHuggingFace(llm=llm)

class BlogState(TypedDict):

    title: str
    outline: str
    blog_content: str
    score: int

def create_outline(state: BlogState) -> BlogState:

    # fetch title
    title = state['title']

    prompt = PromptTemplate(
        template = 'Generate a detailed outline for a blog on the topic - {title}',
        input_variables=['title']
    )
    chain = prompt | model
    outline = chain.invoke({'title':title})

    # update state
    state['outline'] = outline.content

    return state

def create_blog(state: BlogState) -> BlogState:

    title = state['title']
    outline = state['outline']

    prompt = PromptTemplate(
        template = 'Write a detailed blog on the title - {title} using the follwing outline \n {outline}',
        input_variables=['title','outline']
    )
    chain = prompt | model
    blog_content = chain.invoke({'title':title, 'outline':outline})

    state['blog_content'] = blog_content.content
    return state

def evaluate(state: BlogState)-> BlogState:
    
    outline = state['outline']
    blog_content = state['blog_content']

    prompt = PromptTemplate(
        template = '''
            On a scale of 1-10, evaluate the following content basis the given outline
            
            Content: {blog_content}
            Outline: {outline}
            
            Return ONLY a number between 1 and 10. Do not return anything else.
            ''',
        input_variables=['blog_content','outline']
    )
    chain = prompt | model
    score = chain.invoke({'blog_content':blog_content, 'outline':outline})

    state['score'] = score.content
    return state

graph = StateGraph(BlogState)

# nodes
graph.add_node('create_outline', create_outline)
graph.add_node('create_blog', create_blog)
graph.add_node('evaluate', evaluate)

# edges
graph.add_edge(START, 'create_outline')
graph.add_edge('create_outline', 'create_blog')
graph.add_edge('create_blog', 'evaluate')
graph.add_edge('evaluate', END)

# Creating workflow
workflow = graph.compile()

# Fetching the results
intial_state = {'title': 'Rise of AI in India'}
final_state = workflow.invoke(intial_state)

print(final_state)
print("Printing Title\n",final_state['title'])
print("Printing Outline\n",final_state['outline'])
print("Printing Blog\n",final_state['blog_content'])
print("Printing Score\n",final_state['score'])