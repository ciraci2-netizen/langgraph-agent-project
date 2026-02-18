import os
from dotenv import load_dotenv
from typing import TypedDict, List

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import StateGraph, END

load_dotenv()

# =========================
# MODELLO
# =========================
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7
)

# =========================
# SYSTEM PROMPT
# =========================
SYSTEM_PROMPT = """
Sei un agente creativo avanzato.
Puoi usare strumenti per combinare idee e trasformare stili.
Puoi usare più strumenti se necessario.
Costruisci sempre una risposta finale coerente.
"""

# =========================
# TOOLS
# =========================

@tool
def poetry_source(topic: str) -> str:
    """Genera contenuto poetico su un tema."""
    return f"Poesia mistica su {topic}."

@tool
def sci_fi_source(topic: str) -> str:
    """Genera contenuto fantascientifico su un tema."""
    return f"Versione sci-fi di {topic} con tecnologia avanzata."

@tool
def mythology_source(topic: str) -> str:
    """Genera contenuto mitologico su un tema."""
    return f"Versione mitologica di {topic} con dèi antichi."

tools = [poetry_source, sci_fi_source, mythology_source]
llm_with_tools = llm.bind_tools(tools)

# =========================
# TOOL USAGE TRACKER
# =========================

class ToolUsageTracker:
    def __init__(self):
        self.usage_count = {tool.name: 0 for tool in tools}
        self.tool_sequences = []

    def track_usage(self, tool_name: str):
        if tool_name in self.usage_count:
            self.usage_count[tool_name] += 1
            self.tool_sequences.append(tool_name)

    def get_statistics(self):
        return {
            "total_tool_calls": sum(self.usage_count.values()),
            "tool_counts": self.usage_count,
            "most_used": max(self.usage_count.items(), key=lambda x: x[1])[0]
            if any(self.usage_count.values())
            else None,
            "tool_sequences": self.tool_sequences
        }

tracker = ToolUsageTracker()

# =========================
# AGENT STATE
# =========================

class AgentState(TypedDict):
    messages: List

# =========================
# MODEL NODE
# =========================

def call_model(state: AgentState):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": state["messages"] + [response]}

# =========================
# TOOL NODE
# =========================

def call_tool(state: AgentState):
    last_message = state["messages"][-1]

    if not last_message.tool_calls:
        return state

    tool_messages = []

    for call in last_message.tool_calls:
        tool_name = call["name"]
        tool_args = call["args"]

        # Track usage
        tracker.track_usage(tool_name)

        tool_result = next(t for t in tools if t.name == tool_name).invoke(tool_args)

        tool_messages.append(
            ToolMessage(
                content=tool_result,
                tool_call_id=call["id"]
            )
        )

    return {"messages": state["messages"] + tool_messages}

# =========================
# ROUTING
# =========================

def should_continue(state: AgentState):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tool"
    return END

# =========================
# BUILD GRAPH
# =========================

graph = StateGraph(AgentState)

graph.add_node("model", call_model)
graph.add_node("tool", call_tool)

graph.set_entry_point("model")

graph.add_conditional_edges(
    "model",
    should_continue,
    {
        "tool": "tool",
        END: END,
    },
)

graph.add_edge("tool", "model")

app = graph.compile()

# =========================
# TEST INPUTS
# =========================

complaints = [
    "Combina poesia e mitologia su un drago",
    "Trasforma un drago mitologico in versione fantascientifica",
    "Crea una fusione tra poesia, sci-fi e mitologia"
]

def handle_complaint(text: str):
    print("\n" + "=" * 60)
    print(f"INPUT: {text}")
    print("=" * 60 + "\n")

    state = {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=text)
        ]
    }

    result = app.invoke(state)

    print("RISPOSTA:\n")
    print(result["messages"][-1].content)
    print("\n" + "-" * 60)

print("\nTesting agent...\n")

for complaint in complaints:
    handle_complaint(complaint)

# =========================
# TOOL USAGE ANALYSIS
# =========================

print("\n=== TOOL USAGE ANALYSIS ===\n")
stats = tracker.get_statistics()

print(f"Total tool calls: {stats['total_tool_calls']}")
print(f"Tool usage counts: {stats['tool_counts']}")
print(f"Most used tool: {stats['most_used']}")
print(f"Tool sequence: {stats['tool_sequences']}")