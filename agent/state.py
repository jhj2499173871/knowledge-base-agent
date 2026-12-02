"""图的状态：所有节点读写这一个 dict。"""
import operator
from typing import Annotated, TypedDict


class State(TypedDict, total=False):
    question: str          # 用户问题
    intent: str            # 咨询 / 报障 / 计费 / 闲聊
    need_retrieval: bool   # router 的判断
    query: str             # 实际用于检索的查询（可能被改写过）
    hits: list             # [(文本, metadata)]
    answer: str            # 最终回答
    critique: str          # critic 的批评，空串表示通过
    retrieve_tries: int    # 检索尝试次数
    answer_tries: int      # 重答次数
    needs_human: bool      # 是否建议转人工
    # 多轮记忆：每轮追加一条，reducer 负责拼接而不是覆盖
    history: Annotated[list, operator.add]
