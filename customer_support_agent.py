from typing import TypedDict
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langgraph.graph import StateGraph, START, END


# -----------------------------
# Configuration
# -----------------------------
KB_PATH = "customer_support_knowledge_base.txt"   #knowledge base file name
EMBED_MODEL = "gemma2:2b"                         # Model used for LLM + embeddings


# -----------------------------
# Initialize LLM and embeddings
# -----------------------------
llm = ChatOllama(model=EMBED_MODEL)               # Main LLM for reasoning + generation
emb = OllamaEmbeddings(model=EMBED_MODEL)         # Embedding model for knowledge retrieval


# -----------------------------
# State definition for the agent
# -----------------------------
class State(TypedDict):
    email: str                 # Raw customer email
    topic: str                 # Classified topic (Account, Billing, Bug, etc.)
    urgency: str               # Urgency classification (Low, Medium, High)
    decision: str              # 'auto_reply' or 'escalate'
    draft: str                 # Drafted email response
    kb_matches: str            # Extracted relevant KB info
    auto_reply_status: str     # Status message if auto-replied
    human_agent_status: str    # Status message if escalated
    followup: str              # Follow-up email text


# -----------------------------
# Node functions for the graph
# -----------------------------

def classify_topic(state: State):
    """Classify the topic of the email using the LLM."""
    topic = llm.invoke(f"""
        You are a customer support assistant. 
        Read the email from {state['email']} and return 
        a single-word category: Account, Billing, Bug, Feature, 
        Technical, or General. Return only the category word.
    """)
    return {"topic": topic.content}


def classify_urgency(state: State):
    """Classify the urgency level of the email."""
    urgency = llm.invoke(f"""
        You are a customer support assistant. 
        Read the email: {state['email']} and classify its urgency 
        as Low, Medium, or High. Return only the urgency word.
    """)
    return {"urgency": urgency.content}


def match_kb(state: State):
    """Extract relevant information from the knowledge base."""
    kb_content = open(KB_PATH).read()
    relevant_info = llm.invoke(f"""
        You are a customer support assistant. 
        Read the email: {state['email']} and the knowledge base: {kb_content}
        Extract relevant information from the knowledge base that can help address the email.
        Return only the relevant information.
    """)
    return {"kb_matches": relevant_info.content}


def draft_reply(state: State):
    """Draft a professional reply using KB info + urgency tone."""
    draft = llm.invoke(f"""
        You are a customer support assistant. 
        Draft a professional email reply to the following customer email: {state['email']}
        Use the following relevant information from the knowledge base: {state['kb_matches']}
        Ensure the tone matches the urgency level: {state['urgency']}
        Return only the email draft.
    """)
    return {"draft": draft.content}


def decide_action(state: State):
    """
    Simple rule-based decision:
    - If email contains 'unresolved' or 'technical', escalate to human.
    - Otherwise auto-reply.
    """
    if "unresolved" in state['email'].lower() or "technical" in state['email'].lower():
        return "escalate"
    return "auto"


def auto_reply(state: State):
    """Simulate sending an automated reply."""
    return {"auto_reply_status": "Email sent with draft: " + state['draft']}


def human_agent(state: State):
    """Simulate escalating the issue to a human agent."""
    return {"human_agent_status": "Escalated to human agent with draft: " + state['draft']}


def generate_followup(state: State):
    """Generate a polite follow-up email (only used after auto-reply)."""
    followup = llm.invoke(f"""
        You are a customer support assistant. 
        Generate a follow-up email to the customer after sending the initial reply.
        Ensure it is polite and asks if further assistance is needed. 
        If human agent is taking care no follow up needed.
        Return only the follow-up email.
    """)
    return {"followup": followup.content}


# -----------------------------
# Main agent function (initial state)
# -----------------------------
def customer_support_agent(email: str) -> State:
    """Initialize the agent state for a new email."""
    state: State = {
        "email": email,
        "topic": "",
        "urgency": "",
        "decision": "",
        "draft": "",
        "kb_matches": "",
        "followup": None,
        "auto_reply_status": "",
        "human_agent_status": ""
    }


# -----------------------------
# Build the LangGraph workflow
# -----------------------------
graph = StateGraph(State)

# Register nodes
graph.add_node("classify_topic", classify_topic)
graph.add_node("classify_urgency", classify_urgency)
graph.add_node("match_kb", match_kb)
graph.add_node("draft_reply", draft_reply)
graph.add_node("generate_followup", generate_followup)
graph.add_node("auto_reply", auto_reply)
graph.add_node("human_agent", human_agent)

# Define workflow edges
graph.add_edge(START, "classify_topic")
graph.add_edge("classify_topic", "classify_urgency")
graph.add_edge("classify_urgency", "match_kb")
graph.add_edge("match_kb", "draft_reply")

# Conditional branching: auto vs escalate
graph.add_conditional_edges(
    "draft_reply",
    decide_action,
    {"auto": "auto_reply", "escalate": "human_agent"}
)

# Follow-up only after auto-reply
graph.add_edge("auto_reply", "generate_followup")

# End if escalated
graph.add_edge("human_agent", END)

# Compile the graph
final_graph = graph.compile()

# Export graph visualization
graph_image = final_graph.get_graph(xray=True).draw_mermaid_png()
with open("customer_support_agent_graph.png", "wb") as f:
    f.write(graph_image)


# -----------------------------
# Example usage
# -----------------------------
email_text = """Subject: Resetting my password
Hi Support Team,
I am having trouble resetting my password. Can you help me with this issue?
Thanks,
abc
"""

# Run the agent
state = final_graph.invoke({"email": email_text})

# Print results
print("Topic:", state["topic"])
print("Urgency:", state["urgency"])
print("Draft Reply:", state["draft"])
print("Auto Reply Status:", state.get("auto_reply_status", "N/A"))
print("Human Agent Status:", state.get("human_agent_status", "N/A"))
print("Follow-up Email:", state.get("followup", "N/A"))
