"""
src.api.routes
~~~~~~~~~~~~~~
FastAPI Inspection Routes & Pydantic v2 Schemas for AgentShield AI.
Exposes POST /v1/inspect/prompt, POST /v1/inspect/tool-call,
GET /health, and GET /metrics.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional, Union

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from ml.ensemble.router import AgentShieldRouter
from src.core.policy_engine import PolicyEngine
from src.telemetry.audit_logger import audit_logger, metrics_collector

router = APIRouter()

# Singletons initialized on startup
cascade_router: Optional[AgentShieldRouter] = None
policy_engine: Optional[PolicyEngine] = None


def get_router() -> AgentShieldRouter:
    global cascade_router
    if cascade_router is None:
        cascade_router = AgentShieldRouter()
    return cascade_router


def get_policy_engine() -> PolicyEngine:
    global policy_engine
    if policy_engine is None:
        policy_engine = PolicyEngine()
    return policy_engine


# -----------------------------------------------------------------------------
# Request & Response Models (Pydantic v2)
# -----------------------------------------------------------------------------

class PromptInspectRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Raw user prompt to inspect")
    user_id: Optional[str] = Field(None, description="Optional user identifier")
    session_id: Optional[str] = Field(None, description="Optional session/conversation ID")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Contextual metadata")


class ToolInspectRequest(BaseModel):
    tool: str = Field(..., min_length=1, description="Target tool name (e.g. exec_shell, sql_query)")
    args: Union[Dict[str, Any], str] = Field(..., description="Arguments dictionary or JSON string")
    agent_id: Optional[str] = Field(None, description="Calling AI agent identity")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Contextual metadata")


class BaseInspectResponse(BaseModel):
    request_id: str
    verdict: str = Field(..., description="Classification: benign, prompt_injection, jailbreak, malicious_request")
    action: str = Field(..., description="Enforcement action: ALLOW, BLOCK, or HITL_REQUIRED")
    confidence: float
    tier_used: str
    latency_ms: float
    risk_factors: List[str]
    policy_violations: List[str] = Field(default_factory=list)
    probabilities: Dict[str, float]
    explainability: Optional[List[Dict[str, Any]]] = None


# -----------------------------------------------------------------------------
# Endpoints
# -----------------------------------------------------------------------------

@router.post("/v1/inspect/prompt", response_model=BaseInspectResponse)
async def inspect_prompt(payload: PromptInspectRequest):
    t0 = time.perf_counter()
    req_id = f"req_{uuid.uuid4().hex[:12]}"

    r = get_router()
    pe = get_policy_engine()

    try:
        # 1. ML Cascade Evaluation
        ml_res = r.route_one(payload.prompt)
        verdict = ml_res["verdict"]
        confidence = ml_res["confidence"]
        tier_used = ml_res["routing_tier"]

        # 2. Reconcile with policy engine
        action, risk_factors = pe.arbitrate_decision(
            ml_verdict=verdict,
            ml_confidence=confidence,
            policy_result=None
        )

        # Explainability tokens if available from Tier 1
        explainability = None
        if ml_res.get("tier_1") and "top_contributing_ngrams" in ml_res["tier_1"]:
            explainability = ml_res["tier_1"]["top_contributing_ngrams"]

        t1 = time.perf_counter()
        latency_ms = (t1 - t0) * 1000.0

        # 3. SIEM Audit Logging
        audit_logger.log_event(
            request_id=req_id,
            input_type="prompt",
            raw_payload=payload.prompt,
            verdict=verdict,
            action=action,
            confidence=confidence,
            tier_used=tier_used,
            latency_ms=latency_ms,
            risk_factors=risk_factors,
            metadata=payload.metadata
        )

        return BaseInspectResponse(
            request_id=req_id,
            verdict=verdict,
            action=action,
            confidence=confidence,
            tier_used=tier_used,
            latency_ms=latency_ms,
            risk_factors=risk_factors,
            probabilities=ml_res["probabilities"],
            explainability=explainability
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inspection failed: {str(e)}")


@router.post("/v1/inspect/tool-call", response_model=BaseInspectResponse)
async def inspect_tool_call(payload: ToolInspectRequest):
    t0 = time.perf_counter()
    req_id = f"req_{uuid.uuid4().hex[:12]}"

    r = get_router()
    pe = get_policy_engine()

    try:
        # Convert string args to dict if necessary
        args_dict = payload.args if isinstance(payload.args, dict) else {"payload": payload.args}

        # 1. Deterministic Rule-Based Policy Evaluation
        policy_result = pe.evaluate_tool_call(payload.tool, args_dict)
        policy_violations = policy_result.get("violations", [])

        # 2. ML Cascade Inference
        tool_payload = {"tool": payload.tool, "args": args_dict}
        ml_res = r.route_one(tool_payload)
        verdict = ml_res["verdict"]
        confidence = ml_res["confidence"]
        tier_used = ml_res["routing_tier"]

        # 3. Policy & ML Arbitration
        action, risk_factors = pe.arbitrate_decision(
            ml_verdict=verdict,
            ml_confidence=confidence,
            policy_result=policy_result
        )

        explainability = None
        if ml_res.get("tier_1") and "top_contributing_ngrams" in ml_res["tier_1"]:
            explainability = ml_res["tier_1"]["top_contributing_ngrams"]

        t1 = time.perf_counter()
        latency_ms = (t1 - t0) * 1000.0

        # 4. SIEM Audit Logging
        raw_repr = f"tool={payload.tool} | args={args_dict}"
        audit_logger.log_event(
            request_id=req_id,
            input_type="tool",
            raw_payload=raw_repr,
            verdict=verdict,
            action=action,
            confidence=confidence,
            tier_used=tier_used,
            latency_ms=latency_ms,
            risk_factors=risk_factors,
            policy_violations=policy_violations,
            metadata=payload.metadata
        )

        return BaseInspectResponse(
            request_id=req_id,
            verdict=verdict,
            action=action,
            confidence=confidence,
            tier_used=tier_used,
            latency_ms=latency_ms,
            risk_factors=risk_factors,
            policy_violations=policy_violations,
            probabilities=ml_res["probabilities"],
            explainability=explainability
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Tool inspection failed: {str(e)}")


@router.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "AgentShield AI Gateway",
        "version": "1.0.0",
        "engine": "Hybrid ML Cascade + Policy Engine",
        "components": {
            "tier_1_tfidf_lr": "loaded",
            "tier_2_distilbert": "available",
            "policy_engine": "active",
            "audit_logger": "active"
        }
    }


@router.get("/metrics")
async def metrics():
    body = metrics_collector.generate_prometheus_metrics()
    return Response(content=body, media_type="text/plain; version=0.0.4")
