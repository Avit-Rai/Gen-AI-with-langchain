from langchain_core.prompts import PromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.output_parsers import StrOutputParser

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

template1 = PromptTemplate.from_template(
    "Explain the following concept in simple terms: {concept}"
)
template2 = PromptTemplate.from_template(
    "Provide a detailed explanation of the following concept: {topic}"
)

parser = StrOutputParser()

chain = template1 | chat_model | parser | template2 | chat_model | parser

result = chain.invoke({"concept": "Quantum Computing"})
print(result)