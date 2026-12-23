import os
from dotenv import load_dotenv
from typing import Literal, TypedDict
from pydantic import BaseModel, Field
from duckduckgo_search import DDGS
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END

load_dotenv()

class AgentState(TypedDict):
    query: str
    route: str
    context: str
    final_answer: str

class RoutingDecision(BaseModel):
    destination: Literal["db_insurance", "db_motor_laws", "web_search", "direct_chat"] = Field(...,
                                                                                               description=("Route to 'db_insurance' for insurance policies, claims, or coverage of the companies like Star, United India, HDFC, Care. "
                                                                                                            "Route to 'db_motor_laws' for legal sections, traffic violations, and vehicles do's and dont's. "
                                                                                                            "Route to any 'web_searches' for live, dynamic data like stock prices, current gold rates, upcoming movies ,etc or recent news that are non-conversational queries and also anything thats not relevant to the motor laws and insurance policies and anything needing web searches. "
                                                                                                            "Route to 'direct_chat' for basic greetings (e.g., 'how are you', how was the weather, will it rain today, and things that are simple coversational) or general conversational questions and simple general questions in day to day life humans would know, even though some query needs to be web searched but classify it and route it if it is simple conversation. "
        )
    )

def build_rag_app():
    #Loads embeddings, FAISS DBs, and compiles the LangGraph workflow once
    
    # Load your local FAISS databases (allow_dangerous_deserialization=True is required by LangChain for local pickle files)
    hf_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2") # loads Huggingface embedding
    
    db_insurance = FAISS.load_local("faiss_insurance_db", hf_embeddings, allow_dangerous_deserialization=True) # loads local insurance FAISS 
    db_motor_laws = FAISS.load_local("faiss_motor_laws_db", hf_embeddings, allow_dangerous_deserialization=True) # loads local motor vehicles rules and fines FAISS

    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.2)
    router_llm = llm.with_structured_output(RoutingDecision)

    def router_node(state: AgentState) -> dict:
        decision = router_llm.invoke([
            SystemMessage(content="You are a smart routing agent. Classify the user query based on the contents actually mentioned like a logical person. Some of the queries are simple conversational and some needs web searches and some are actually simple conversational but needs web searches, smartly route it."),
            HumanMessage(content=state["query"])
        ])
        return {"route": decision.destination}

    def retrieve_insurance_node(state: AgentState) -> dict:
        docs = db_insurance.similarity_search(state["query"], k=3)
        context = "\n---\n".join([d.page_content for d in docs])
        return {"context": context}

    def retrieve_motor_laws_node(state: AgentState) -> dict:
        docs = db_motor_laws.similarity_search(state["query"], k=3)
        context = "\n---\n".join([d.page_content for d in docs])
        return {"context": context}

    def web_search_node(state: AgentState) -> dict:
        results = DDGS().text(state["query"], max_results=3)
        context = "\n---\n".join([f"{r['title']}: {r['body']}" for r in results])
        return {"context": context}

    def aggregator_node(state: AgentState) -> dict:
        if state["route"] == "direct_chat":
            prompt = f"Respond conversationally like person to person to this user input: '{state['query']}'"
        else:
            prompt = f"""Use the provided context to answer the user's query accurately possible. If the context does not contain the answer, say you don't have the enough information, and if the information is not enough to give it as a response then say that the information you have is not enough.

Context:
{state['context']}

User Query: {state['query']}
Answer:"""

        response = llm.invoke(prompt)

        # Safely extract plain text if Gemini returns a list of content blocks
        if isinstance(response.content, list):
            final_text = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in response.content
            )
        else:
            final_text = str(response.content)

        return {"final_answer": final_text.strip()}

    workflow = StateGraph(AgentState)
    workflow.add_node("Router", router_node)
    workflow.add_node("Retrieve_Insurance", retrieve_insurance_node)
    workflow.add_node("Retrieve_Motor_Laws", retrieve_motor_laws_node)
    workflow.add_node("Web_Search", web_search_node)
    workflow.add_node("Aggregator", aggregator_node)

    workflow.add_edge(START, "Router")
    workflow.add_conditional_edges(
        "Router",
        lambda state: state["route"],
        {
            "db_insurance": "Retrieve_Insurance",
            "db_motor_laws": "Retrieve_Motor_Laws",
            "web_search": "Web_Search",
            "direct_chat": "Aggregator"
        }
    )
    workflow.add_edge("Retrieve_Insurance", "Aggregator")
    workflow.add_edge("Retrieve_Motor_Laws", "Aggregator")
    workflow.add_edge("Web_Search", "Aggregator")
    workflow.add_edge("Aggregator", END)

    return workflow.compile()