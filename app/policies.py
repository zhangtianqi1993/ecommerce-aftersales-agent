"""合成售后政策文档与确定性规则。

说明：条款为参照公开电商平台常见售后规则整理的合成文本，仅用于个人项目演示，
不代表任何真实平台政策。退款资格与金额一律由本模块的确定性函数计算，
不由大语言模型直接决策。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


BASE_NOW = date(2026, 11, 15)  # 固定评测基准日，保证结果可复现


@dataclass(frozen=True)
class PolicyClause:
    clause_id: str
    title: str
    text: str
    tags: tuple[str, ...]


POLICIES: list[PolicyClause] = [
    PolicyClause(
        "POL-01",
        "七天无理由退货",
        "自签收之日起7日内，商品保持完好且不影响二次销售的，可申请无理由退货。"
        "退款金额为订单实付金额，退回运费由买家承担，已投保运费险的按保单理赔。",
        ("退货", "无理由", "7天", "退款", "运费"),
    ),
    PolicyClause(
        "POL-02",
        "质量问题退货",
        "自签收之日起15日内，经核实商品存在质量问题的，支持退货退款或换货，"
        "来回运费由商家承担，退款金额为订单实付金额。",
        ("质量问题", "退货", "换货", "15天", "运费"),
    ),
    PolicyClause(
        "POL-03",
        "物流异常与超时",
        "发货后72小时无物流轨迹更新，或承诺配送时效届满后48小时仍未妥投的，"
        "判定为物流异常；用户可申请核查，核实后按订单实付金额的5%发放补偿券，最高50元。",
        ("物流", "异常", "超时", "72小时", "补偿"),
    ),
    PolicyClause(
        "POL-04",
        "退款人工审批阈值",
        "单笔退款金额大于500元，或退货原因涉及拆封争议、影响二次销售争议、"
        "客户投诉升级的，工单必须进入人工审批节点，由审批人确认后方可执行退款。",
        ("人工审批", "500元", "争议", "退款", "权限"),
    ),
    PolicyClause(
        "POL-05",
        "换货与库存校验",
        "签收后15日内可申请同规格换货，系统需先校验目标 SKU 库存；"
        "库存不足时自动转为退货退款建议并提示用户确认。",
        ("换货", "库存", "15天"),
    ),
    PolicyClause(
        "POL-06",
        "退款进度查询",
        "用户与客服可按订单号或售后单号查询退款进度，状态包括待审核、待人工审批、"
        "退款处理中、已退款、已驳回；该操作为只读查询，不改变业务状态。",
        ("退款进度", "查询", "只读", "状态"),
    ),
    PolicyClause(
        "POL-07",
        "角色权限与受控操作",
        "用户仅可查询本人订单并提交本人售后申请；客服可创建与更新工单、执行规则校验；"
        "只有审批人角色可以执行退款审批与金额确认。所有写操作需携带幂等键并写入审计日志。",
        ("权限", "角色", "审批人", "幂等", "审计", "越权"),
    ),
    PolicyClause(
        "POL-08",
        "人工转接规则",
        "用户连续2轮对话信息不足、诉求涉及投诉或争议、或命中人工审批阈值时，"
        "系统转接人工客服并保留完整会话摘要与工单上下文。",
        ("转人工", "投诉", "争议", "信息不足", "接管"),
    ),
]


def evaluate_refund_eligibility(
    order: dict, reason: str, request_date: date = BASE_NOW
) -> dict:
    """确定性退款资格与金额计算；任何分支都不依赖大模型推断。"""
    signed = order.get("signed_date")
    paid = float(order["paid_amount"])
    status = order["status"]

    if status not in ("delivered", "return_requested", "logistics_exception"):
        return {
            "eligible": False,
            "amount": 0.0,
            "need_approval": False,
            "policy_ids": ["POL-01", "POL-02"],
            "reason": "订单当前状态不支持售后申请",
        }

    try:
        days = (request_date - date.fromisoformat(signed)).days if signed else 999
    except (TypeError, ValueError):
        days = 999
    if reason == "质量问题" and days <= 15:
        amount, clauses = paid, ["POL-02"]
    elif reason in ("七天无理由", "不想要了") and days <= 7:
        amount, clauses = paid, ["POL-01"]
    else:
        return {
            "eligible": False,
            "amount": 0.0,
            "need_approval": False,
            "policy_ids": ["POL-01", "POL-02"],
            "reason": f"超出对应政策期限（签收后 {days} 天）或原因不在受理范围",
        }

    # 当前确定性规则仅实现金额阈值（>500 元）；POL-04 中的争议/投诉升级
    # 由 graph.check_slots / handoff_to_human 按 POL-08 转人工处理，不由本函数判定。
    need_approval = amount > 500
    if need_approval:
        clauses.append("POL-04")
    return {
        "eligible": True,
        "amount": round(amount, 2),
        "need_approval": need_approval,
        "policy_ids": clauses,
        "reason": "符合政策条款，金额由确定性规则计算",
    }
