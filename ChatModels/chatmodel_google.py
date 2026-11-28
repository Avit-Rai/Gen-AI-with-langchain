from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleRateLimitError
from dotenv import load_dotenv

load_dotenv()

chat_model = ChatGoogleGenerativeAI(model="gemini-3.8-flash")

try:
    result = chat_model.invoke("Write a poem about the beauty of nature.")
    print(result.content)
except GoogleRateLimitError as error:
    print("Gemini API quota exceeded. Check billing/quota or wait for the retry period.")
    print(error)