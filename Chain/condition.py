from langchain_core.prompts import PromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableParallel, RunnableBranch, RunnableLambda
from typing import Literal
llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 256,
        "return_full_text": False,
    },
)
chat_model = ChatHuggingFace(llm=llm)

parser = StrOutputParser()
class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(description="The sentiment of the feedback")

parser2 = PydanticOutputParser(pydantic_object=Feedback)  
prompt1= PromptTemplate(
    template="Classify the following feedback as positive or negative:\n{feedback} \n {format_instruction}",
    input_variables=['feedback'],
    partial_variables={"format_instruction": parser2.get_format_instructions()}
)

classifier_chain = prompt1 | chat_model | parser2

print(classifier_chain.invoke({"feedback": "The product is amazing and exceeded my expectations!"}))
prompt2= PromptTemplate(
    template="write an appropiate response to postitive feedback:\n{feedback}",
    input_variables=['feedback'],
)   

prompt3= PromptTemplate(
    template="write an appropiate response to negative feedback:\n{feedback}",
    input_variables=['feedback'],
) 

branch_chain = RunnableBranch(
    (lambda x: x.sentiment == "positive", prompt2 | chat_model| parser), #(condition, chain)
    (lambda x: x.sentiment == "negative", prompt3 | chat_model | parser), #(condition, chain)    
    RunnableLambda(lambda x: "could not find sentiment") #default chain if no condition is met
)
chain = classifier_chain | branch_chain
print(chain.invoke({"feedback": "The product is amazing and exceeded my expectations!"}))

chain.get_graph().print_ascii()