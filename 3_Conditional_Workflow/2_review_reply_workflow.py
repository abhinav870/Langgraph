from langgraph.graph import StateGraph, START, END
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from typing import Annotated, Literal, TypedDict

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    max_new_tokens = 200,
    temperature=0.5
)

model = ChatHuggingFace(llm=llm)

class SentimentSchema(BaseModel):
    sentiment: Literal["positive","negative"] = Field(description="Give the sentiment of the review")

class DiagnosisSchema(BaseModel):
    issue_type: Literal["UX", "Performance", "Bug", "Support", "Other"] = Field(description='The category of issue mentioned in the review')
    tone: Literal["Angry", "Frustrated", "Disappointed", "Calm"] = Field(description='The emotional tone expressed by the user')
    urgency: Literal["Low", "Medium", "High"] = Field(description='How urgent or critical the issue appears to be')

# Creating PydanticOutputParser and PromptTemplate to be later used while doing chain.invoke() for getting the sentiment of the review
parser = PydanticOutputParser(pydantic_object=SentimentSchema)

# Creating PydanticOutputParser and PromptTemplate to be later used while doing chain.invoke() for getting the diagnosis of negative sentiment of the review
parser2 = PydanticOutputParser(pydantic_object=DiagnosisSchema)

template = PromptTemplate(
    template='''
        Give me the sentiment of the following review\n{review}. 
        
        STRICT INSTRUCTIONS:
        - Return ONLY a JSON object
        - DO NOT include explanations
        - DO NOT include markdown (no ```json)
        - DO NOT include any text before or after JSON
        - Output must start with {{ and end with }}
        
        Return ONLY valid JSON. Do not include explanations or code.\n {format_instruction}
        ''',

    input_variables=['review'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

template2 = PromptTemplate(
    template='''
    Analyze the following review and provide diagnosis.

    STRICT INSTRUCTIONS:
    - Return ONLY a JSON object
    - DO NOT include explanations
    - DO NOT include markdown (no ```json)
    - DO NOT include any text before or after JSON
    - Output must start with {{ and end with }}

    Review:
    {review}

    {format_instruction}
    ''',
    input_variables=['review'],
    partial_variables={'format_instruction': parser2.get_format_instructions()}
)

# Creating Template for Positive Response to be used later
positive_template = PromptTemplate(
    template='''
    Write a warm thank-you message in response to this review:

    "{review}"

    Also, kindly ask the user to leave feedback on our website.
    ''',
    input_variables=['review']
)

# Creating Template for Negative Response to be used later
negative_template = PromptTemplate(
    template='''
    You are a support assistant.

    The user had a "{issue_type}" issue,
    sounded "{tone}",
    and marked urgency as "{urgency}".

    Write an empathetic, helpful resolution message.
    ''',
    input_variables=['issue_type', 'tone', 'urgency']
)

class ReviewState(TypedDict):
    review: str
    sentiment: str
    diagnosis: dict
    response: str

# This function finds the sentiment of the review. It makes sure that the review is strictly basis the Pydantic SentimentSchema defined above
def find_sentiment(state: ReviewState):
    
    review = state['review']

    chain = template | model | parser 
    result = chain.invoke({'review':review})

    return {'sentiment':result.sentiment}

def check_sentiment(state: ReviewState):

    sentiment = state['sentiment']

    if sentiment=='positive':
        return 'positive_response'
    else:
        return 'run_diagnosis'
    
def positive_response(state: ReviewState):
    
    review = state['review']
    
    chain = positive_template | model
    result = chain.invoke({'review':review}) 

    return {'response':result.content}

def negative_response(state: ReviewState):

    diagnosis = state['diagnosis']

    chain = negative_template | model
    
    result = chain.invoke({
        'issue_type': diagnosis['issue_type'],
        'tone': diagnosis['tone'],
        'urgency': diagnosis['urgency']
    })

    return {'response': result.content}
     
def run_diagnosis(state: ReviewState):
    
    review = state['review']
    
    chain = template2 | model | parser2
    result = chain.invoke({'review':review})

    return {'diagnosis': result.model_dump()}


graph = StateGraph(ReviewState)

graph.add_node('find_sentiment',find_sentiment)
graph.add_node('run_diagnosis',run_diagnosis)
graph.add_node('positive_response',positive_response)
graph.add_node('negative_response',negative_response)

graph.add_edge(START,'find_sentiment')
graph.add_conditional_edges('find_sentiment',check_sentiment)
graph.add_edge('run_diagnosis','negative_response')
graph.add_edge('negative_response',END)
graph.add_edge('positive_response',END)

workflow = graph.compile()

initial_state={'review': "I’ve been trying to log in cfor over an hour now, and the app keeps freezing on the authentication screen. I even tried reinstalling it, but no luck. This kind of bug is unacceptable, especially when it affects basic functionality."}
# initial_state={'review': "This is a shit product. Such a waste of money. Never purchase a product of this brand"}
final_state = workflow.invoke(initial_state)
print(final_state)




