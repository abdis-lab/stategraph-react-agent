"""Simulated ops tools. Two are safe (read-only) and two are sensitive (need human approval)."""

from __future__ import annotations

from langchain_core.tools import tool

# Every sensitive action that actually runs is recorded here (tests use it as a spy).
EXECUTION_LOG: list[tuple[str, dict]] = []

_METRICS = {
    "checkout": {"cpu_pct": 91, "memory_pct": 78, "p95_latency_ms": 1240, "error_rate_pct": 2.4, "replicas": 3},
    "search": {"cpu_pct": 44, "memory_pct": 52, "p95_latency_ms": 210, "error_rate_pct": 0.1, "replicas": 4},
    "payments": {"cpu_pct": 63, "memory_pct": 70, "p95_latency_ms": 380, "error_rate_pct": 0.3, "replicas": 2},
}
_BALANCES = {"ACME-001": 12450.75, "GLOBEX-042": 310.20, "INITECH-007": 0.0}


@tool
def query_service_metrics(service_name: str) -> dict:
    """Get current CPU, memory, p95 latency, error rate and replica count for a service
    (checkout, search, payments). Read-only."""
    data = _METRICS.get(service_name.lower().strip())
    if data is None:
        return {"error": f"Unknown service '{service_name}'. Known: {', '.join(_METRICS)}"}
    return {"service": service_name, **data}


@tool
def check_billing_balance(account_id: str) -> dict:
    """Look up the current billing balance in USD for an account id. Read-only."""
    if account_id not in _BALANCES:
        return {"error": f"Unknown account '{account_id}'."}
    return {"account_id": account_id, "balance_usd": _BALANCES[account_id]}


@tool
def scale_kubernetes_cluster(service_name: str, replica_count: int) -> str:
    """Change the number of replicas for a service. SENSITIVE: needs human approval."""
    if not 1 <= int(replica_count) <= 50:
        return "Error: replica_count must be between 1 and 50."
    EXECUTION_LOG.append(("scale_kubernetes_cluster", {"service_name": service_name, "replica_count": replica_count}))
    return f"Scaled {service_name} to {replica_count} replicas (simulated)."


@tool
def execute_wire_transfer(recipient_id: str, amount_usd: float) -> str:
    """Send money to a recipient. SENSITIVE: needs human approval."""
    if not 0 < float(amount_usd) <= 10_000:
        return "Error: amount_usd must be between 0 and 10,000."
    EXECUTION_LOG.append(("execute_wire_transfer", {"recipient_id": recipient_id, "amount_usd": amount_usd}))
    return f"Wire transfer of ${float(amount_usd):,.2f} to {recipient_id} queued (simulated)."


scale_kubernetes_cluster.metadata = {"is_sensitive": True}
execute_wire_transfer.metadata = {"is_sensitive": True}

TOOLS = [query_service_metrics, check_billing_balance, scale_kubernetes_cluster, execute_wire_transfer]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
SENSITIVE_TOOLS = {t.name for t in TOOLS if (t.metadata or {}).get("is_sensitive")}
