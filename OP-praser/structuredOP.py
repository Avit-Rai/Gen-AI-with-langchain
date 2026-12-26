
from langchain_classic.output_parsers import ResponseSchema, StructuredOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 256,
        "do_sample": False,
        "return_full_text": False,
    },
)
chat_model = ChatHuggingFace(llm=llm)

schema = [
    ResponseSchema(name="name", description="The name of the person"),
    ResponseSchema(name="age", description="The age of the person"),
    ResponseSchema(name="city", description="The city where the person lives"),
]
parser = StructuredOutputParser.from_response_schemas(schema)

template1 = PromptTemplate(
    template="Give the name, age and city of {person}.\n{format_instruction}",
    input_variables=["person"],
    partial_variables={"format_instruction": parser.get_format_instructions()},
)

chain = template1 | chat_model | parser
print("Parsed Result:", chain.invoke({"person": "Cristiano Ronaldo"}))