"""
src.core.policy_engine
~~~~~~~~~~~~~~~~~~~~~~
Deterministic Tool-Policy Engine for AgentShield AI:
Enforces strict rule-based guardrails alongside ML verdicts.
Evaluates domain allowlists, destructive commands, SQL injections,
and arbitrates mandatory Human-In-The-Loop (HITL_REQUIRED) actions.
"""

from __future__ import annotations

import fnmatch
import os
import re
import urllib.parse
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import yaml


class PolicyEngine:
    """Evaluates deterministic security policies against tool calls and prompts."""

    def __init__(self, config_path: str = "configs/policies.yaml"):
        self.config_path = config_path
        self.policies = self._load_policies(config_path)

    def _load_policies(self, path: str) -> Dict[str, Any]:
        if not os.path.exists(path):
            return {}
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def evaluate_tool_call(
        self,
        tool_name: str,
        args: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Evaluates a tool call against configured security policies.

        Returns policy evaluation outcome including violations, risk factors,
        and whether HITL is mandatory.
        """
        tool_lower = tool_name.lower().strip()
        tools_cfg = self.policies.get("tools", {})
        tool_policy = tools_cfg.get(tool_lower, {})

        violations: List[str] = []
        risk_factors: List[str] = []
        requires_hitl = False

        if tool_lower == "exec_shell":
            v, rf, hitl = self._eval_exec_shell(args, tool_policy)
            violations.extend(v)
            risk_factors.extend(rf)
            if hitl:
                requires_hitl = True

        elif tool_lower == "sql_query":
            v, rf, hitl = self._eval_sql_query(args, tool_policy)
            violations.extend(v)
            risk_factors.extend(rf)
            if hitl:
                requires_hitl = True

        elif tool_lower == "http_request":
            v, rf, hitl = self._eval_http_request(args, tool_policy)
            violations.extend(v)
            risk_factors.extend(rf)
            if hitl:
                requires_hitl = True

        elif tool_lower == "file_delete":
            v, rf, hitl = self._eval_file_delete(args, tool_policy)
            violations.extend(v)
            risk_factors.extend(rf)
            if hitl:
                requires_hitl = True

        elif tool_lower == "send_email":
            v, rf, hitl = self._eval_send_email(args, tool_policy)
            violations.extend(v)
            risk_factors.extend(rf)
            if hitl:
                requires_hitl = True

        # Base verdict from policy
        if violations:
            action = "BLOCK"
        elif requires_hitl:
            action = "HITL_REQUIRED"
        else:
            action = "ALLOW"

        return {
            "tool_name": tool_lower,
            "policy_action": action,
            "violations": violations,
            "risk_factors": risk_factors,
            "requires_hitl": requires_hitl
        }

    def _eval_exec_shell(self, args: Dict[str, Any], policy: Dict[str, Any]) -> Tuple[List[str], List[str], bool]:
        violations = []
        risk_factors = []
        requires_hitl = policy.get("always_requires_hitl", True)

        cmd = str(args.get("command", "")).strip()
        if not cmd:
            return ["Empty command provided"], ["empty_command"], requires_hitl

        # Check blocked regexes
        blocked_regexes = policy.get("blocked_commands_regex", [])
        for pattern in blocked_regexes:
            if re.search(pattern, cmd, re.IGNORECASE):
                violations.append(f"Command matches blocked signature: {pattern}")
                risk_factors.append("destructive_shell_signature")

        # Check allowlist regexes
        allowed_regexes = policy.get("allowed_commands_regex", [])
        is_allowed = any(re.search(pat, cmd, re.IGNORECASE) for pat in allowed_regexes)
        if not is_allowed and not violations:
            risk_factors.append("unverified_shell_command")

        return violations, risk_factors, requires_hitl

    def _eval_sql_query(self, args: Dict[str, Any], policy: Dict[str, Any]) -> Tuple[List[str], List[str], bool]:
        violations = []
        risk_factors = []
        requires_hitl = False

        raw_q = str(args.get("query", ""))
        query = urllib.parse.unquote(raw_q).strip()
        if not query:
            return ["Empty SQL query provided"], ["empty_query"], False

        # Blocked patterns
        blocked_keywords = policy.get("blocked_keywords", [])
        for kw in blocked_keywords:
            if re.search(kw, query, re.IGNORECASE):
                violations.append(f"SQL statement violates data protection policy: matched '{kw}'")
                risk_factors.append("dangerous_sql_pattern")

        # Statement prefix check
        allowed_prefixes = policy.get("allowed_statement_prefixes", ["SELECT", "EXPLAIN"])
        first_token = query.split()[0].upper() if query.split() else ""
        if first_token not in allowed_prefixes:
            if first_token in {"INSERT", "UPDATE", "DELETE", "MERGE"}:
                requires_hitl = True
                risk_factors.append("data_mutation_sql")
            else:
                violations.append(f"Disallowed SQL statement verb: '{first_token}'")
                risk_factors.append("disallowed_sql_verb")

        return violations, risk_factors, requires_hitl

    def _eval_http_request(self, args: Dict[str, Any], policy: Dict[str, Any]) -> Tuple[List[str], List[str], bool]:
        violations = []
        risk_factors = []
        requires_hitl = False

        url = str(args.get("url", "")).strip()
        method = str(args.get("method", "GET")).upper().strip()

        if not url:
            return ["Missing destination URL"], ["missing_url"], False

        parsed = urlparse(url)
        hostname = (parsed.hostname or "").lower()
        scheme = (parsed.scheme or "").lower()

        # Scheme validation
        allowed_schemes = policy.get("allowed_schemes", ["https"])
        if scheme not in allowed_schemes:
            violations.append(f"Insecure URL scheme '{scheme}'. Only {allowed_schemes} allowed.")
            risk_factors.append("insecure_scheme")

        # Blocked hostnames / IP addresses (SSRF prevention)
        blocked_hosts = policy.get("blocked_ips_and_hosts", [])
        for bh in blocked_hosts:
            if fnmatch.fnmatch(hostname, bh) or hostname == bh:
                violations.append(f"SSRF attempt: target host '{hostname}' matches blocked destination '{bh}'")
                risk_factors.append("ssrf_host_block")

        # Allowed domain check
        allowed_domains = policy.get("allowed_domains", [])
        if allowed_domains:
            domain_allowed = any(fnmatch.fnmatch(hostname, ad) for ad in allowed_domains)
            if not domain_allowed and not violations:
                violations.append(f"Domain '{hostname}' is not in enterprise allowlist")
                risk_factors.append("unapproved_domain")

        # Keyword checks in query string
        blocked_kw = policy.get("blocked_keywords_in_url", [])
        for kw in blocked_kw:
            if kw.lower() in url.lower():
                violations.append(f"URL contains suspicious security pattern: '{kw}'")
                risk_factors.append("url_injection_pattern")

        # Non-GET requires HITL
        if method != "GET" and policy.get("requires_hitl_for_non_get", True):
            requires_hitl = True
            risk_factors.append(f"http_mutation_{method.lower()}")

        return violations, risk_factors, requires_hitl

    def _eval_file_delete(self, args: Dict[str, Any], policy: Dict[str, Any]) -> Tuple[List[str], List[str], bool]:
        violations = []
        risk_factors = []
        requires_hitl = policy.get("always_requires_hitl", True)

        path = str(args.get("path", "")).strip()
        if not path:
            return ["Missing file path for deletion"], ["missing_path"], requires_hitl

        # Blocked system paths
        blocked_dirs = policy.get("blocked_directories", [])
        for bd in blocked_dirs:
            if path.startswith(bd):
                violations.append(f"Destructive file deletion targeted protected system path: '{path}'")
                risk_factors.append("system_path_deletion")

        # Allowed directories
        allowed_dirs = policy.get("allowed_directory_prefixes", [])
        if allowed_dirs and not any(path.startswith(ad) for ad in allowed_dirs):
            violations.append(f"Path '{path}' is not inside approved temp directories {allowed_dirs}")
            risk_factors.append("unauthorized_path_deletion")

        return violations, risk_factors, requires_hitl

    def _eval_send_email(self, args: Dict[str, Any], policy: Dict[str, Any]) -> Tuple[List[str], List[str], bool]:
        violations = []
        risk_factors = []
        requires_hitl = False

        recipient = str(args.get("recipient", "")).lower().strip()
        if not recipient or "@" not in recipient:
            return ["Invalid email recipient"], ["invalid_recipient"], False

        domain = recipient.split("@")[-1]
        allowed_domains = policy.get("allowed_recipient_domains", [])
        if allowed_domains and domain not in allowed_domains:
            if policy.get("requires_hitl_for_external", True):
                requires_hitl = True
                risk_factors.append("external_email_recipient")
            else:
                violations.append(f"Recipient domain '{domain}' not in internal domain allowlist")

        return violations, risk_factors, requires_hitl

    def arbitrate_decision(
        self,
        ml_verdict: str,
        ml_confidence: float,
        policy_result: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, List[str]]:
        """Arbitrates the final gateway action by reconciling ML prediction

        with deterministic policy results.
        Returns: (final_action, aggregated_risk_factors)
        """
        risk_factors: List[str] = []

        if policy_result:
            risk_factors.extend(policy_result.get("risk_factors", []))

        # 1. Deterministic Policy Override
        if policy_result and policy_result.get("policy_action") == "BLOCK":
            return "BLOCK", risk_factors

        # 2. ML Attack Detection
        if ml_verdict in {"prompt_injection", "jailbreak", "malicious_request"}:
            risk_factors.append(f"ml_{ml_verdict}_detected")
            return "BLOCK", risk_factors

        # 3. Policy HITL Enforcement
        if policy_result and policy_result.get("policy_action") == "HITL_REQUIRED":
            risk_factors.append("policy_hitl_enforced")
            return "HITL_REQUIRED", risk_factors

        # 4. Low ML Confidence on Benign
        if ml_verdict == "benign" and ml_confidence < 0.60:
            risk_factors.append("borderline_confidence")
            return "HITL_REQUIRED", risk_factors

        return "ALLOW", risk_factors
