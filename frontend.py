# dependancies

import streamlit as st
import requests
#-----------------------------------------------------------------------------

API_URL = "http://127.0.0.1:8000/ask/stream"

# Set up page configurations
st.set_page_config(
    page_title="the RAG",
    page_icon="💻",
    layout="centered"
)

# ABOUT sidebar
st.sidebar.title("ABOUT")

# sidebar markdown 1
st.sidebar.markdown("""
### 🎯 WHAT IT DOES:
This is a friendly neighbourhood RAG application which has informations on people's insurance 
policies and as well as with domestic and commercial vehicles insurance policies, road rules and 
traffic rules violation and its fines. All these informations are in local FAISS vector Databases. 
Also this Rag application answers for general questions which may need web search for the conclusion and 
also acts as a personal chit-chatter. The application smartly route the query by understanding its context 
and fetching the information from the database or answering normal questions like a chat bot. The query 
asked is smartly analyzed whether the response is in the database or it needs web search or it is general 
personalized talk back chatbot.
""")

st.sidebar.subheader("🛠️ Tech Stack")
tech_stack = [
    "Python",
    "FastAPI",
    "Streamlit",
    "Gemini AI",
    "FAISS (vector DB)",
    "HuggingFace Embedding",
    "Langchain",
    "Langgraph"
]
for tech in tech_stack:
    st.sidebar.markdown(f"- **{tech}**")

st.sidebar.subheader("🔗 Source Code")
st.sidebar.link_button("💻 Go to GitHub Repository", "https://github.com/cecsranjethaswinr23-collab/Router_Rag", use_container_width=True)

st.sidebar.markdown("### 👨‍💻 Developed By")
st.sidebar.markdown("**Ranjeth Aswin Ravindran**")
st.sidebar.caption("Data Scientist / AI Engineer")

# Email bar
st.sidebar.markdown("""
📧 **Contact:** cecsranjethaswinr23@gmail.com
""")
# --------------------------#

# Main page 

# 1. title
st.title("Smart RAG")
st.markdown(""" This RAG application recognizes the query and smartly answers the query based on its 
context, in the local vector Databases it has vectors of informations about health insurance policies and 
domestic/commercial vehicle insurance policies with the Tamilnadu traffic rules and violations with the 
informations about fines for violations, also analyze if the query needs web search or the query is simply conversational.

It respond to you like a personalized chatbot which answers you from the informations you have it in your database and 
also talks to you like a person (this is the idea behind the architecture)...
""")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_query := st.chat_input("Ask about insurance policies, motor laws, or live info..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        try:
            with requests.post(API_URL, json={"query": user_query}, stream=True, timeout=60) as response:
                # --- Handle Pre-Stream HTTP Error Codes ---
                if response.status_code == 400:
                    st.warning(response.json().get("detail", "Please enter a valid question."))
                elif response.status_code == 422:
                    st.error("Invalid request format. Please refresh and try again.")
                elif response.status_code == 503:
                    st.info(response.json().get("detail", "Service is starting up. Try again shortly."))
                elif response.status_code != 200:
                    st.error(f"Unexpected server error (HTTP {response.status_code}).")
                else:
                    # --- Stream Tokens Live ---
                    def stream_chunks():
                        for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
                            if chunk:
                                yield chunk

                    full_response = st.write_stream(stream_chunks())

                    # Only save clean responses to chat history
                    if "[ERROR:" not in full_response:
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": full_response
                        })

        except requests.exceptions.ConnectionError:
            st.error("Cannot reach the backend server. Ensure FastAPI is running on port 8000.")
        except requests.exceptions.Timeout:
            st.error("The request timed out. The server took too long to respond.")