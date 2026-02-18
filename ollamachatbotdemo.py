# streamlit + langchain + ollama (LLM - gemma2:2b model)

import streamlit as st
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Step 1: Create prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond clearly."),
        ("human", "Question: {question}")
    ]
)

# Step 2: Streamlit UI
st.title("LangChain Demo with Gemma Model (Ollama)")

input_text = st.text_input("What question do you have in your mind?")

# Step 3: Load Ollama model
llm = Ollama(model="gemma2:2b")

# Step 4: Create chain
output_parser = StrOutputParser()
chain = prompt | llm | output_parser

# Step 5: Run when user enters text
if input_text:
    response = chain.invoke({"question": input_text})
    st.write(response)
