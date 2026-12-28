from langchain_core.prompts import PromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.runnables import RunnableParallel, RunnableBranch, RunnableSequence, RunnableLambda
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser, JsonOutputParser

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

prompt1 = PromptTemplate(
    template="write a report {topic} in detail",
    input_variables=['topic'],
)

prompt2 = PromptTemplate(
    template="summarize the following {text}",
    input_variables=['text'],
)

parser1 = StrOutputParser()
#topic > prompt1 > chat_model > parser1 > 
# if more than 500 words > prompt2 > chat_model > parser1
# if less than 500 words > return the result 
report_gen_chain = RunnableSequence(
    prompt1,
    chat_model,
    parser1
)

branch_chain = RunnableBranch(
    (lambda x: len(x.split()) > 500, RunnableSequence(
        prompt2,
        chat_model,
        parser1
    )), #(condition, chain)
    RunnablePassthrough() #default chain if no condition is met
)
final_chain = RunnableSequence(
    report_gen_chain,
    branch_chain
)
result = final_chain.invoke({"topic": "Quantum Computing"})
print(result)