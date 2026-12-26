from langchain_core.prompts import PromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.output_parsers import JsonOutputParser

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 256,
        "temperature": 0.7,
        "do_sample": True,
        "return_full_text": False,
    },
)
chat_model = ChatHuggingFace(llm=llm)
parser = JsonOutputParser()

template1 = PromptTemplate(
    template="Explain the name, age and city of dr. doom : {format_instruction}",
    input_variables=[],
    partial_variables={"format_instruction": parser.get_format_instructions()}
)
prompt1 = template1.format()

result1 = chat_model.invoke(prompt1)
print(result1)

final_result = parser.parse(result1.content)
print("Parsed Result:", final_result)
print(type(final_result))


## using chain 
chain = template1 | chat_model | parser
result = chain.invoke({})
print("Chain Result:", result)