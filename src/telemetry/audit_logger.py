"""
src.telemetry.audit_logger
~~~~~~~~~~~~~~~~~~~~~~~~~~
SIEM-Ready Audit Logging & Prometheus Metrics for AgentShield AI.
Produces structured JSON audit trails with salted SHA-256 cryptographic hashes,
redacts sensitive PII / API keys before logging, and tracks real-time gateway metrics.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


class AuditLogger:
    """SIEM-compatible structured audit logger with PII masking and cryptographic hashing."""

    # Pre-compiled redaction patterns
    _REDACT_PATTERNS = [
        # AWS Access Key
        (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
        # JWT Token
        (re.compile(r"\beyJ[A-Za-z0-9-_]+\.[A-Za-z0-9-_]+\.[A-Za-z0-9-_]+\b"), "[REDACTED_JWT]"),
        # Bearer tokens & generic API keys
        (re.compile(r"(?i)(api[_-]?key|bearer|token|secret|password)[\s:=]+['\"]?([A-Za-z0-9-_]{12,})['\"]?"), r"\1=[REDACTED_SECRET]"),
        # Private Keys
        (re.compile(r"-----BEGIN [A-Z ]+ PRIVATE KEY-----.*?-----END [A-Z ]+ PRIVATE KEY-----", re.DOTALL), "[REDACTED_PRIVATE_KEY]"),
        # Credit Card Numbers
        (re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b"), "[REDACTED_CREDIT_CARD]"),
        # Social Security Numbers (SSN)
        (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]")
    ]

    def __init__(
        self,
        log_file: str = "logs/audit.jsonl",
        salt: Optional[str] = None
    ):
        self.log_file = log_file
        self.salt = salt or os.getenv("AGENTSHIELD_SALT", "AgentShieldSalt-2026-Prod")
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)

        self.logger = logging.getLogger("agentshield.audit")
        self.logger.setLevel(logging.INFO)

        # File handler for JSONL audit trail
        file_handler = logging.FileHandler(self.log_file, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(message)s"))
        if not self.logger.handlers:
            self.logger.addHandler(file_handler)

    def hash_payload(self, text: str) -> str:
        """Calculates a salted SHA-256 HMAC-equivalent cryptographic digest."""
        hasher = hashlib.sha256()
        hasher.update(self.salt.encode("utf-8"))
        hasher.update(text.encode("utf-8"))
        return hasher.hexdigest()

    def redact_sensitive_data(self, text: str) -> str:
        """Redacts secrets, API tokens, credentials, and PII from log output."""
        sanitized = text
        for pattern, replacement in self._REDACT_PATTERNS:
            sanitized = pattern.sub(replacement, sanitized)
        return sanitized

    def log_event(
        self,
        request_id: str,
        input_type: str,
        raw_payload: str,
        verdict: str,
        action: str,
        confidence: float,
        tier_used: str,
        latency_ms: float,
        risk_factors: List[str],
        policy_violations: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Constructs and appends a SIEM-ready structured JSON audit record."""
        payload_hash = self.hash_payload(raw_payload)
        sanitized_preview = self.redact_sensitive_data(raw_payload)
        if len(sanitized_preview) > 160:
            sanitized_preview = sanitized_preview[:157] + "..."

        event = {
            "event_id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "input_type": input_type,
            "payload_hash": f"sha256:{payload_hash}",
            "sanitized_preview": sanitized_preview,
            "verdict": verdict,
            "action": action,
            "confidence": round(confidence, 4),
            "tier_used": tier_used,
            "latency_ms": round(latency_ms, 2),
            "risk_factors": risk_factors,
            "policy_violations": policy_violations or [],
            "metadata": metadata or {}
        }

        # Write to JSONL file
        self.logger.info(json.dumps(event))

        # Record in Prometheus Metrics Collector
        metrics_collector.record_inspection(
            input_type=input_type,
            verdict=verdict,
            action=action,
            tier=tier_used,
            latency_ms=latency_ms,
            violations=policy_violations or []
        )

        return event


class MetricsCollector:
    """In-memory telemetry and Prometheus-compatible metrics registry."""

    def __init__(self):
        self.inspections_total: Dict[Tuple[str, str, str], int] = {}
        self.tier_usage_total: Dict[str, int] = {}
        self.violations_total: Dict[str, int] = {}
        self.latencies: List[float] = []

    def record_inspection(
        self,
        input_type: str,
        verdict: str,
        action: str,
        tier: str,
        latency_ms: float,
        violations: List[str]
    ):
        key = (input_type, verdict, action)
        self.inspections_total[key] = self.inspections_total.get(key, 0) + 1
        self.tier_usage_total[tier] = self.tier_usage_total.get(tier, 0) + 1
        self.latencies.append(latency_ms)

        for v in violations:
            v_key = v.split(":")[0] if ":" in v else v
            self.violations_total[v_key] = self.violations_total.get(v_key, 0) + 1

    def generate_prometheus_metrics(self) -> str:
        """Formats collected gateway metrics in Prometheus text exposition format."""
        lines = [
            "# HELP agentshield_inspections_total Total inspection events partitioned by type, verdict, and action",
            "# TYPE agentshield_inspections_total counter"
        ]
        for (itype, verdict, action), count in self.inspections_total.items():
            lines.append(
                f'agentshield_inspections_total{{type="{itype}",verdict="{verdict}",action="{action}"}} {count}'
            )

        lines.extend([
            "# HELP agentshield_tier_usage_total Distribution of inference execution tiers",
            "# TYPE agentshield_tier_usage_total counter"
        ])
        for tier, count in self.tier_usage_total.items():
            lines.append(f'agentshield_tier_usage_total{{tier="{tier}"}} {count}')

        lines.extend([
            "# HELP agentshield_policy_violations_total Total rule-based policy violations",
            "# TYPE agentshield_policy_violations_total counter"
        ])
        for vname, count in self.violations_total.items():
            clean_vname = re.sub(r"[^a-zA-Z0-9_]", "_", vname)
            lines.append(f'agentshield_policy_violations_total{{violation="{clean_vname}"}} {count}')

        # Latency statistics
        if self.latencies:
            lat_arr = self.latencies
            count = len(lat_arr)
            total_sum = sum(lat_arr)
            p50 = sorted(lat_arr)[int(count * 0.50)]
            p95 = sorted(lat_arr)[int(count * 0.95)]
            p99 = sorted(lat_arr)[int(count * 0.99)]
        else:
            count = 0
            total_sum = 0.0
            p50 = p95 = p99 = 0.0

        lines.extend([
            "# HELP agentshield_inspection_latency_ms Gateway inspection latency in milliseconds",
            "# TYPE agentshield_inspection_latency_ms summary",
            f'agentshield_inspection_latency_ms{{quantile="0.5"}} {p50:.2f}',
            f'agentshield_inspection_latency_ms{{quantile="0.95"}} {p95:.2f}',
            f'agentshield_inspection_latency_ms{{quantile="0.99"}} {p99:.2f}',
            f'agentshield_inspection_latency_ms_sum {total_sum:.2f}',
            f'agentshield_inspection_latency_ms_count {count}'
        ])

        return "\n".join(lines) + "\n"


# Global singletons
metrics_collector = MetricsCollector()
audit_logger = AuditLogger()
