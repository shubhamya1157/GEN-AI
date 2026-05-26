from dotenv import load_dotenv
load_dotenv()

from langchain_ollama import ChatOllama
from langchain_community.utilities import GoogleSerperAPIWrapper
from langgraph.checkpoint.memory import MemorySaver
from langchain.agents import create_agent

import streamlit as st


# LLM
llm = ChatOllama(model="gemma4")


# Search tool
search = GoogleSerperAPIWrapper()

tools = [search.run]


if "memory" not in st.session_state:
    st.session_state.memory = MemorySaver()
    st.session_state.history = []





# Agent
agent = create_agent(
    model=llm,
    tools=tools,
    checkpointer = st.session_state.memory,
    system_prompt = "You can search on google"
    
)

st.title("Disscuss your idea")
st.markdown("Powerd by IdeOn")


for messages in st.session_state.history:
    role = messages["role"]
    content = messages["content"]
    st.chat_message(role).markdown(content)




query = st.chat_input("Ask anything")

if query:

    
    st.chat_message("user").markdown(query)
    st.session_state.history.append({"role":"user","content":query})

    # Exit condition
    if query.lower() in ["exit", "quit", "goodbye"]:
        st.chat_message("assistant").markdown("Goodbye, see you soon!")

    else:

        response = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": query
                    }
                ]
            },
            config={
                "configurable": {
                    "thread_id": "1"
                }
            }
        )

        st.chat_message("assistant").markdown(
            response["messages"][-1].content
        )
        st.session_state.history.append({"role":"ai","content":response["messages"][-1].content})

