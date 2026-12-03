"""
Out-of-Band Policy-as-Code, Least-Privilege MCP & HITL Approval Engine.
Implements Pillars 2, 3, and 5 of the AI Agent Defense Framework:
- Deterministic tool allowlisting and least-privilege MCP scope checks
- Human-in-the-Loop (HITL) mandatory approval for high-stakes actions
- Multi-turn taint tracking (iMIST defense) and encoded/HTML/1-pixel exfiltration blocking
"""

from privacy_gateway.core.policy.policy_engine import (
    AgentPolicyEngine,
    PolicyDecision,
    PolicyAction,
)

__all__ = ["AgentPolicyEngine", "PolicyDecision", "PolicyAction"]
