from langchain_core.prompts import PromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 256,
        "return_full_text": False,
    },
)
chat_model = ChatHuggingFace(llm=llm)


class Person(BaseModel):
    name: str = Field(description="The name of the person")
    age: int = Field(description="The age of the person")
    city: str = Field(description="The city where the person lives")


parser = PydanticOutputParser(pydantic_object=Person)

template1 = PromptTemplate(
    template="Give the name, age and city of one football player from {country}.\n{format_instruction}",
    input_variables=["country"],
    partial_variables={"format_instruction": parser.get_format_instructions()},
)

chain = template1 | chat_model | parser
result = chain.invoke({"country": "Portugal"})
print("Result:", result)

prompt1 = template1.format(country="Portugal")
print("Prompt:", prompt1)
result1 = chat_model.invoke(prompt1)
final_result = parser.parse(result1.content)
print("Parsed Result:", final_result)


