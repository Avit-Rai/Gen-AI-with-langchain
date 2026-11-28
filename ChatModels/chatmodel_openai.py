from langchain_openai import ChatOpenAI
from dotenv import load_dotenv # load environment variables from .env file
load_dotenv()

chat_model = ChatOpenAI(model_name="gpt-4")
result = chat_model.invoke("Write a poem about the beauty of nature.") # prompt to the LLM
print(result)

print(result.content) # print the content of the response   

