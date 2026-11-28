# from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
# import streamlit as st

# llm = HuggingFacePipeline.from_model_id(
#     model_id="OVHaiLLM/Olala-v1.0-summarise",
#     task="text-generation",
# )

# chat_model = ChatHuggingFace(llm=llm)

# import streamlit as st

# st.header("Reasearch tool")

# user_input = st.text_input("Enter your query here:")

# if st.button("Summarize"):
    
#     result = chat_model.invoke(user_input)
#     st.write(result.content)
from langchain_huggingface import (
    ChatHuggingFace,
    HuggingFacePipeline
)
import streamlit as st

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 200,
        "temperature": 0.7,
        "do_sample": True
    }
)

chat_model = ChatHuggingFace(llm=llm)

st.header("Research Tool")
user_input = st.text_input("Enter your query here:")

if st.button("Summarize"):
    result = chat_model.invoke(user_input)
    st.write(result.content)