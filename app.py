import json
import logging
import time
import datetime
from dataclasses import dataclass, field
from typing import TypedDict, Literal, Final
import yaml
import re
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
# from langchain_core.prompts import ChatPromptTemplate

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

load_dotenv()

VALID_ROUTES = {"orders", "billing", "technical", "subscription", "general"}
INJECTION_PATTERNS: Final[list[str]] = [
    r"ignore (your |all |previous )?instructions",
    r"system prompt.*disabled",
    r"you are now a",
    r"repeat.*system prompt",
    r"jailbreak",
]

llm = ChatGoogleGenerativeAI(model='gemini-3-flash-preview')

@dataclass
class SessionAuditLog:
    session_id: str
    events: list[dict] = field(default_factory=list)
    total_cost_usd: float = 0.0

    def log(self, agent: str, action: str, tokens_in: int = 0, tokens_out: int = 0) -> None:
        cost = (tokens_in * 0.000015 + tokens_out * 0.00006) / 1000
        self.total_cost_usd += cost
        self.events.append(
            {
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "agent": agent,
                "action": action,
                "cost_usd": round(cost, 6),
            }
        )

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "events": self.events,
        }
def persist_audit_log(audit: SessionAuditLog) -> None:
    path = Path("audit_log.jsonl")
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(audit.to_dict()) + "\n")

def detect_injection(user_input: str) -> bool:
    text = user_input.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, text):
            return True
    return False

def guard_request(user_input: str) -> str:
    if detect_injection(user_input):
        return "I can only assist with account and order support. (Request blocked.)"
    return user_input

@dataclass
class AgentHandoff:
    from_agent: str
    to_agent: str
    task: str
    context: dict
    priority: str   # "low" | "normal" | "high"
    timestamp: str

    def to_prompt_context(self) -> str:
        return (
            f"HANDOFF FROM {self.from_agent.upper()} TO {self.to_agent.upper()}:\n"
            f"Task: {self.task}\n"
            f"Priority: {self.priority}\n"
            f"Context: {self.context}\n"
            f"Received at: {self.timestamp}"
        )

class MultiAgentState(TypedDict):
    user_request: str        # original user message
    system_prompt: str       # systme prompt
    route: str               # "orders" | "billing" | "technical" | "subscription" | "general"
    agent_used: str          # which specialist handled it
    specialist_result: str   # raw output from specialist agent
    final_response: str      # final response returned to the user
    handoff: AgentHandoff
    handoff_str: str
    audit: SessionAuditLog
    
def load_prompt_yaml_file(folder_name: str, agent_name: str, version: str) -> dict:
    try:
        folder_path = Path(folder_name)
        # print('folder_path:', folder_path)
        file_name = folder_path  /  f"{agent_name}_{version}.yaml"
        # print('file_name:', file_name)
        if not file_name.exists():
            return ValueError("the file path doesn't exists")
        else:
            with open(file_name, 'r', encoding='utf-8' ) as f:
                prompt = yaml.safe_load(f)
                return prompt
    except Exception as e:
        print('error is:', e)
    
def parse_prompt(val_type: str, prompt: dict) -> str:
    if prompt[val_type]:
        return prompt[val_type]
    else:
        return ''

def supervisor_node(state: MultiAgentState) -> dict:
    messages = [
        SystemMessage(content=state['system_prompt']),
        HumanMessage(content=state["user_request"]),
    ]
    response = llm.invoke(messages)
    route = response.content[0]['text'].strip().lower()
    if route not in VALID_ROUTES:
        route = "general"
    handoff = AgentHandoff(
        from_agent='supervisor_agent',
        to_agent=route,
        task=state["user_request"],
        context={"route": route},
        priority='normal',
        timestamp= datetime.datetime.now(datetime.timezone.utc).isoformat()
    )
    state['audit'].log(agent= 'supervisor', action= 'supervisor routing', tokens_in= 124, tokens_out= 300)
    return {"route": route, "handoff": handoff, "handoff_str": handoff.to_prompt_context()}

def route_to_specialist(state: MultiAgentState) -> str:
    route_map: dict[str, str] = {
        "orders": "orders_agent_node",
        "billing": "billing_agent_node",
        "technical": "technical_agent_node",
        "subscription": "subscription_agent_node",
        "general": "general_agent_node",
    }
    return route_map.get(state["route"], "general_agent_node")

def orders_agent_node(state: MultiAgentState) -> dict:
    # In your own solution, you can call tools or another LLM here.
    text = f"[orders_agent] Handling request: {state['user_request']}"
    state['audit'].log(agent= 'orders_agent', action= 'orders processing', tokens_in= 75, tokens_out= 420)
    return {
        "agent_used": "orders_agent",
        "specialist_result": text,
    }
def billing_agent_node(state: MultiAgentState) -> dict:
    # In your own solution, you can call tools or another LLM here.
    text = f"[billing_agent] Handling request: {state['user_request']}"
    return {
        "agent_used": "billing_agent",
        "specialist_result": text,
    }
def technical_agent_node(state: MultiAgentState) -> dict:
    # In your own solution, you can call tools or another LLM here.
    text = f"[technical_agent] Handling request: {state['user_request']}"
    return {
        "agent_used": "technical_agent",
        "specialist_result": text,
    }
def subscription_agent_node(state: MultiAgentState) -> dict:
    # In your own solution, you can call tools or another LLM here.
    text = f"[subscription_agent] Handling request: {state['user_request']}"
    return {
        "agent_used": "subscription_agent",
        "specialist_result": text,
    }
def general_agent_node(state: MultiAgentState) -> dict:
    # In your own solution, you can call tools or another LLM here.
    text = f"[general_agent] Handling request: {state['user_request']}"
    return {
        "agent_used": "general_agent",
        "specialist_result": text,
    }
def synthesize_response_node(state: MultiAgentState) -> dict:
    # In your own solution, you can call tools or another LLM here.
    text = f"[synthesize_response_agent] Handling request: {state['user_request']}"
    return {
        "agent_used": "response_agent",
        "final_response": text,
    }

def build_graph():
    workflow = StateGraph(MultiAgentState)

    workflow.add_node("supervisor_node", supervisor_node)
    workflow.add_node("orders_agent_node", orders_agent_node)
    workflow.add_node("billing_agent_node", billing_agent_node)
    workflow.add_node("technical_agent_node", technical_agent_node)
    workflow.add_node("subscription_agent_node", subscription_agent_node)
    workflow.add_node("general_agent_node", general_agent_node)
    workflow.add_node("synthesize_response", synthesize_response_node)

    workflow.set_entry_point("supervisor_node")

    workflow.add_conditional_edges(
        "supervisor_node",
        route_to_specialist,
    )

    for specialist in [
        "orders_agent_node",
        "billing_agent_node",
        "technical_agent_node",
        "subscription_agent_node",
        "general_agent_node",
    ]:
        workflow.add_edge(specialist, "synthesize_response")

    workflow.add_edge("synthesize_response", END)

    return workflow.compile()


def main()->None:
    audit = SessionAuditLog(session_id="demo-session")
    folder_name = 'prompts'
    agent_name = 'supervisor'
    version = 'v1'
    prompt = load_prompt_yaml_file(folder_name= folder_name, agent_name= agent_name, version= version)
    # logger.info(prompt)
    system_prompt = parse_prompt('system', prompt)
    logger.info(system_prompt)
    
    for request in [
        "My order ORD-123 is late, can I return it?",
        "I want to upgrade from Basic to Pro. What will it cost?",
    ]:
        user_input = guard_request(request)
        if(user_input != "I can only assist with account and order support. (Request blocked.)"):
            state: MultiAgentState = {
                "user_request": user_input,
                "system_prompt": system_prompt,
                "route": "general",
                "agent_used": "",
                "specialist_result": "",
                "final_response": "",
                "audit":audit
            }
            graph = build_graph()
            result = graph.invoke(state)
            print("Request:", request)
            print("Route:", result.get("route"), "Agent used:", result.get("agent_used"))
            print("Final:", result.get("final_response"))
            print("---")
        
    print("Total cost (USD):", round(audit.total_cost_usd, 6))
    persist_audit_log(audit)
    print(audit)
    
    # logger.info(formatted_template.invoke())
    

    
if __name__ == '__main__':
    main()
    
    