"""合成订单、物流与售后单数据。

所有数据均为程序生成的合成样本，不对应任何真实用户、订单或平台。
"""

from __future__ import annotations

from copy import deepcopy


def build_initial_state() -> dict:
    return {
        "orders": deepcopy(ORDERS),
        "logistics": deepcopy(LOGISTICS),
        "tickets": deepcopy(TICKETS),
        "refunds": deepcopy(REFUNDS),
        "inventory": deepcopy(INVENTORY),
    }


ORDERS: dict[str, dict] = {
    "ORD-1001": {
        "order_id": "ORD-1001", "user_id": "U-01", "sku": "SKU-A",
        "item": "无线蓝牙耳机", "paid_amount": 299.0,
        "status": "delivered", "signed_date": "2026-11-10", "logistics_id": "LG-1001",
    },
    "ORD-1002": {
        "order_id": "ORD-1002", "user_id": "U-02", "sku": "SKU-B",
        "item": "便携显示器", "paid_amount": 1299.0,
        "status": "delivered", "signed_date": "2026-11-08", "logistics_id": "LG-1002",
    },
    "ORD-1003": {
        "order_id": "ORD-1003", "user_id": "U-03", "sku": "SKU-C",
        "item": "机械键盘", "paid_amount": 499.0,
        "status": "logistics_exception", "signed_date": None, "logistics_id": "LG-1003",
    },
    "ORD-1004": {
        "order_id": "ORD-1004", "user_id": "U-04", "sku": "SKU-A",
        "item": "无线蓝牙耳机", "paid_amount": 299.0,
        "status": "delivered", "signed_date": "2026-10-20", "logistics_id": "LG-1004",
    },
    "ORD-1005": {
        "order_id": "ORD-1005", "user_id": "U-05", "sku": "SKU-D",
        "item": "智能手表", "paid_amount": 899.0,
        "status": "delivered", "signed_date": "2026-11-12", "logistics_id": "LG-1005",
    },
    "ORD-1006": {
        "order_id": "ORD-1006", "user_id": "U-06", "sku": "SKU-E",
        "item": "手机保护壳", "paid_amount": 59.0,
        "status": "shipped", "signed_date": None, "logistics_id": "LG-1006",
    },
    "ORD-1007": {
        "order_id": "ORD-1007", "user_id": "U-07", "sku": "SKU-F",
        "item": "桌面台灯", "paid_amount": 189.0,
        "status": "delivered", "signed_date": "2026-11-14", "logistics_id": "LG-1007",
    },
    "ORD-1008": {
        "order_id": "ORD-1008", "user_id": "U-08", "sku": "SKU-B",
        "item": "便携显示器", "paid_amount": 1299.0,
        "status": "refunded", "signed_date": "2026-10-30", "logistics_id": "LG-1008",
    },
}

LOGISTICS: dict[str, dict] = {
    "LG-1001": {"logistics_id": "LG-1001", "carrier": "合成快递A", "last_update": "2026-11-10", "hours_since_update": 0, "exception": False, "trace": ["已发货", "运输中", "已签收"]},
    "LG-1002": {"logistics_id": "LG-1002", "carrier": "合成快递B", "last_update": "2026-11-08", "hours_since_update": 0, "exception": False, "trace": ["已发货", "运输中", "已签收"]},
    "LG-1003": {"logistics_id": "LG-1003", "carrier": "合成快递C", "last_update": "2026-11-06", "hours_since_update": 96, "exception": True, "trace": ["已发货", "运输中", "滞留超过72小时"]},
    "LG-1004": {"logistics_id": "LG-1004", "carrier": "合成快递A", "last_update": "2026-10-20", "hours_since_update": 0, "exception": False, "trace": ["已发货", "已签收"]},
    "LG-1005": {"logistics_id": "LG-1005", "carrier": "合成快递B", "last_update": "2026-11-12", "hours_since_update": 0, "exception": False, "trace": ["已发货", "已签收"]},
    "LG-1006": {"logistics_id": "LG-1006", "carrier": "合成快递C", "last_update": "2026-11-14", "hours_since_update": 24, "exception": False, "trace": ["已发货", "运输中"]},
    "LG-1007": {"logistics_id": "LG-1007", "carrier": "合成快递A", "last_update": "2026-11-14", "hours_since_update": 0, "exception": False, "trace": ["已发货", "已签收"]},
    "LG-1008": {"logistics_id": "LG-1008", "carrier": "合成快递B", "last_update": "2026-10-30", "hours_since_update": 0, "exception": False, "trace": ["已发货", "已签收"]},
}

TICKETS: dict[str, dict] = {
    "TK-2001": {"ticket_id": "TK-2001", "order_id": "ORD-1008", "status": "resolved", "type": "退货退款", "amount": 1299.0},
}

REFUNDS: dict[str, dict] = {
    "RF-3001": {"refund_id": "RF-3001", "order_id": "ORD-1008", "status": "已退款", "amount": 1299.0},
}

INVENTORY: dict[str, int] = {"SKU-A": 42, "SKU-B": 7, "SKU-C": 0, "SKU-D": 15, "SKU-E": 100, "SKU-F": 23}
