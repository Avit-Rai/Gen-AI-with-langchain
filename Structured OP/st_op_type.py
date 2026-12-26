from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional, Literal

load_dotenv()
model = ChatOpenAI(model_name="gpt-3.5-turbo-instruct")
class Review(TypedDict):
    
    summary: Annotated[str, "A brief summary of the review"]
    sentiment: Annotated[str, "The sentiment of the review (positive/negative/neutral)"]
    pros: Annotated[Optional[str], "The positive aspects of the review"]
    cons: Annotated[Optional[str], "The negative aspects of the review"]
    
    
structured_model = model.with_structured_output(Review)

result = structured_model.invoke("it is nice")

print(result)  # Output: {'summary': 'The statement is positive.', 'sentiment': 'positive'}
print(result['summary'])  # Output: The statement is positive.
print(result['sentiment'])  # Output: positive