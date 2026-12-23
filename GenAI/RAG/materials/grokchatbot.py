import os
from dotenv import load_dotenv
load_dotenv()    #faiss-cpu


os.environ["LANGCHAIN_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_API_KEY"]="true"
os.environ["LANGCHAIN_PROJECT"]=os.getenv("LANGCHAIN_PROJECT")
groq_api_key=os.getenv("GROQ_API_KEY")


#from langchain_community.llms import Ollama
import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


prompt=ChatPromptTemplate.from_messages(
    [
        ("system","you are a helpful assistant.please respond to the question asked"),
        ("user","Question:{question}")
    ]
)

st.title("langchain demo with groq")
input_text=st.text_input("what question you have in mind")


#from langchain_community.chat_models import ChatOllama
from langchain_core.output_parsers import StrOutputParser

from langchain_groq import ChatGroq

# Updated with correct model name
chat = ChatGroq(
    temperature=0,
    model_name="llama-3.1-8b-instant"  # or other valid models below
)

output_parser = StrOutputParser()
chain = prompt | chat | output_parser


if input_text:
    st.write(chain.invoke({"question":input_text}))