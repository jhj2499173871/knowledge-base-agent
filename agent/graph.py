"""主图：router 分三路，answer→critic 带一条重答回边，出口统一记历史。"""
from langgraph.graph import END, StateGraph

from agent import nodes
from agent.state import State


def build(checkpointer=None):
    g = StateGraph(State)

    g.add_node("router", nodes.router)
    g.add_node("retrieve", nodes.retrieve)
    g.add_node("answer", nodes.answer)
    g.add_node("critic", nodes.critic)
    g.add_node("reply_short", nodes.reply_short)
    g.add_node("handoff", nodes.handoff)
    g.add_node("remember", nodes.remember)

    g.set_entry_point("router")
    g.add_conditional_edges("router", nodes.route_after_router,
                            {"retrieve": "retrieve",
                             "reply_short": "reply_short",
                             "handoff": "handoff"})
    g.add_edge("retrieve", "answer")
    g.add_edge("answer", "critic")
    g.add_conditional_edges("critic", nodes.route_after_critic,
                            {"answer": "answer", "remember": "remember"})
    g.add_edge("reply_short", "remember")
    g.add_edge("handoff", "remember")
    g.add_edge("remember", END)

    return g.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    print(build().get_graph().draw_mermaid())
