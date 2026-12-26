from langgraph.graph import StateGraph,START, END

from langchain_core.prompts import PromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser

from typing import TypedDict, Literal, Annotated
from pydantic import BaseModel, Field
import operator
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    max_new_tokens = 200,
    temperature=0.5
)

generator_llm= ChatHuggingFace(llm=llm)
evaluator_llm= ChatHuggingFace(llm=llm)
optimizer_llm= ChatHuggingFace(llm=llm)

class TweetState(TypedDict):
    topic: str
    tweet: str
    evaluation: Literal["approved","needs_improvement"]
    feedback: str

    iteration: int
    max_iteration: int

class TweetEvaluation(BaseModel):
    evaluation: Literal["approved", "needs_improvement"] = Field(..., description="Final evaluation result.")
    feedback: str = Field(..., description="feedback for the tweet.")

parser = PydanticOutputParser(pydantic_object=TweetEvaluation)

generate_template = PromptTemplate(
    template='''
    You are a funny and clever Twitter/X influencer.

    Write a short, original, and hilarious tweet on the topic: "{topic}"

    Rules:
    - Do NOT use question-answer format
    - Max 280 characters
    - Use observational humor, irony, sarcasm, or cultural references
    - Think in meme logic, punchlines, or relatable takes
    - Use simple, day-to-day English
    ''',
    input_variables=['topic']
)

eval_template = PromptTemplate(
    template='''
        You are a ruthless Twitter critic.

        Evaluate this tweet:

        Tweet: "{tweet}"

        Criteria:
        1. Originality
        2. Humor
        3. Punchiness
        4. Virality
        5. Format

        Auto-reject if:
        - Q&A format
        - >280 chars
        - setup-punchline joke

        Return ONLY valid JSON:
        {format_instruction}
        ''',
    input_variables=['tweet'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

optimize_template = PromptTemplate(
    template='''
        You punch up tweets for virality and humor based on given feedback.

        Improve the tweet based on this feedback:
        "{feedback}"

        Topic: "{topic}"

        Original Tweet:
        {tweet}

        Re-write it as a short, viral-worthy tweet.

        Rules:
        - Avoid Q&A style
        - Stay under 280 characters
        - Make it funnier, sharper, and more shareable
        ''',
    input_variables=['feedback', 'topic', 'tweet']
)

def generate_tweet(state: TweetState):

    topic = state['topic']

    chain = generate_template | generator_llm

    result = chain.invoke({'topic': topic})

    return {
        'tweet': result.content
    }

def evaluate_tweet(state: TweetState):

    tweet = state['tweet']

    chain = eval_template | evaluator_llm | parser
    result = chain.invoke({'tweet': tweet})

    return {
        'evaluation': result.evaluation,
        'feedback': result.feedback
    }

def optimize_tweet(state: TweetState):

    tweet = state['tweet']
    topic = state['topic']
    feedback = state['feedback']

    chain = optimize_template | optimizer_llm

    result = chain.invoke({
        'feedback': feedback,
        'topic': topic,
        'tweet': tweet
    })

    iteration = state['iteration'] + 1

    return {
        'tweet': result.content,
        'iteration': iteration
    }

def route_evaluation(state: TweetState):
    
    evaluation = state['evaluation']
    iteration = state['iteration']
    max_iteration = state['max_iteration']

    if evaluation == 'approved' or iteration >= max_iteration:
        return "approved"
    else:
        return "needs_improvement"
     

graph = StateGraph(TweetState)

graph.add_node('generate',generate_tweet)
graph.add_node('evaluate',evaluate_tweet)
graph.add_node('optimize',optimize_tweet)

graph.add_edge(START,'generate')
graph.add_edge('generate','evaluate')
graph.add_conditional_edges('evaluate',route_evaluation, {"approved":END, "needs_improvement":'optimize'})
graph.add_edge('optimize','evaluate')

workflow = graph.compile()

initial_state = {
    "topic": "IPL cricket league",
    "iteration": 1,
    "max_iteration": 5
}
final_state = workflow.invoke(initial_state)
print(final_state)


"""

ABOUT add_conditional_edges():

Mode 1: Return actual node names ✅
def router(state):
    return 'positive_response'   # node name

graph.add_conditional_edges('node', router)


Mode 2: Return labels (NOT node names)

def router(state):
    return 'approved'   # label, not node

HERE since the router doesn' return the name of the node, here we must specify the name of the routed_node below:    

graph.add_conditional_edges(
    'node',
    router,
    {
        'approved': END,
        'needs_improvement': 'optimize'
    }
)
"""
