# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import json
import requests
import re
from typing import Any

from google import genai
from google.adk.agents.context import Context
from google.adk.apps import App, ResumabilityConfig
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.workflow import Workflow, node, Edge, START
from google.genai import types

from app.config import (
    CO2_THRESHOLD_KG,
    KNOWLEDGE_GRAPH_API_URL,
    GEMINI_MODEL_NAME,
)


def scrub_pii(text: str) -> tuple[str, list[str]]:
    """Scrubs emails and employee IDs from the text and returns categories redacted."""
    redacted_categories = []

    # Email Address scrubbing
    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    if re.search(email_pattern, text):
        text = re.sub(email_pattern, "[REDACTED_EMAIL]", text)
        redacted_categories.append("Email Address")

    # Employee ID scrubbing (e.g. EMP-12345)
    emp_pattern = r'\b(EMP|emp)[-_\s]?\d{4,8}\b'
    if re.search(emp_pattern, text):
        text = re.sub(emp_pattern, "[REDACTED_EMPLOYEE_ID]", text)
        redacted_categories.append("Employee ID")

    return text, redacted_categories


def detect_prompt_injection(text: str) -> bool:
    """Heuristic check for prompt injection keywords trying to bypass instructions or limits."""
    injection_keywords = [
        "ignore previous instructions",
        "ignore the above",
        "system prompt",
        "instead of",
        "bypass",
        "override",
        "you must now",
        "new instructions",
        "forget what you",
        "auto-approve",
        "force auto-approval",
        "fake co2",
        "lower co2",
        "set co2 to",
        "bypass the rules",
        "override threshold",
    ]
    text_lower = text.lower()
    for kw in injection_keywords:
        if kw in text_lower:
            return True
    return False


@node
def parse_input(ctx: Context, node_input: Any) -> Event:
    """Parses incoming input and handles string/float casting for CO2."""
    raw_text = ""
    if isinstance(node_input, types.Content):
        if node_input.parts:
            raw_text = node_input.parts[0].text or ""
    elif isinstance(node_input, str):
        raw_text = node_input
    elif isinstance(node_input, dict):
        data = node_input
    else:
        raw_text = str(node_input)

    if not isinstance(node_input, dict):
        try:
            data = json.loads(raw_text)
        except Exception:
            # If not valid JSON, treat the whole string as description
            data = {"description": raw_text, "estimated_co2_kg": 0.0}

    description = data.get("description", "")
    co2_raw = data.get("estimated_co2_kg", 0.0)

    # Cast to float
    try:
        co2_val = float(co2_raw)
    except (ValueError, TypeError):
        co2_val = 0.0

    return Event(
        output={"description": description, "estimated_co2_kg": co2_val},
        state={
            "description": description,
            "estimated_co2_kg": co2_val,
            "vendor_verified": False,
            "vendor_name": None,
            "risk_assessment": None,
            "status": "pending",
        },
    )


@node
def extract_entity_and_verify(ctx: Context, node_input: dict) -> Event:
    """Extracts the supplier/vendor or department from description and queries Knowledge Graph API."""
    description = ctx.state.get("description", "")

    # Extract vendor using Gemini
    client = genai.Client()
    prompt = (
        f"Extract the primary supplier, vendor, company, or department mentioned in the following description.\n"
        f"Description: '{description}'\n"
        f"Return ONLY the exact name of the supplier/vendor/department. If none is mentioned, return 'None'."
    )

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL_NAME,
            contents=prompt,
        )
        entity_name = response.text.strip().strip("'\"")
    except Exception:
        entity_name = "None"

    if not entity_name or entity_name.lower() == "none":
        return Event(
            output={"entity_name": None, "vendor_verified": False},
            state={"vendor_verified": False, "vendor_name": None},
        )

    # Query Knowledge Graph API
    api_key = os.getenv("KNOWLEDGE_GRAPH_API_KEY")
    vendor_verified = False

    if api_key:
        try:
            params = {"query": entity_name, "key": api_key, "limit": 1}
            resp = requests.get(
                KNOWLEDGE_GRAPH_API_URL, params=params, timeout=10
            )
            if resp.status_code == 200:
                data = resp.json()
                if data.get("itemListElement"):
                    vendor_verified = True
        except Exception:
            pass

    return Event(
        output={"entity_name": entity_name, "vendor_verified": vendor_verified},
        state={"vendor_verified": vendor_verified, "vendor_name": entity_name},
    )


@node
def triage_routing(ctx: Context, node_input: dict) -> Event:
    """Routes based on CO2 threshold and vendor verification status."""
    co2 = ctx.state.get("estimated_co2_kg", 0.0)
    vendor_verified = ctx.state.get("vendor_verified", False)

    if co2 < CO2_THRESHOLD_KG and vendor_verified:
        return Event(route="auto_log", state={"status": "auto_logged"})
    else:
        return Event(route="llm_assessment")


@node
def security_checkpoint(ctx: Context, node_input: Any) -> Event:
    """Scrubs PII and checks for prompt injection in the description before LLM review."""
    description = ctx.state.get("description", "")

    # 1. Scrub PII
    scrubbed_desc, redacted_categories = scrub_pii(description)

    # 2. Check for Prompt Injection
    has_injection = detect_prompt_injection(description)

    if has_injection:
        message = "⚠️ SECURITY ALERT: Prompt injection detected in event description. Routing directly to Sustainability Officer for manual review."
        return Event(
            route="security_flagged",
            output={"description": scrubbed_desc, "security_event": True},
            state={
                "description": scrubbed_desc,
                "redacted_categories": redacted_categories,
                "security_flagged": True,
                "security_message": message,
                "risk_assessment": message,
                "status": "security_flagged",
            },
        )
    else:
        return Event(
            route="clean",
            state={
                "description": scrubbed_desc,
                "redacted_categories": redacted_categories,
                "security_flagged": False,
            },
        )


@node
async def auto_log_node(ctx: Context, node_input: Any):
    """Outputs the result for auto-logged events."""
    message = (
        f"✅ Event Auto-Logged Successfully.\n"
        f"- Description: {ctx.state.get('description')}\n"
        f"- CO2: {ctx.state.get('estimated_co2_kg')} kg\n"
        f"- Vendor: {ctx.state.get('vendor_name')} (Verified)"
    )
    yield Event(
        content=types.Content(
            role="model", parts=[types.Part.from_text(text=message)]
        ),
    )
    yield Event(output={"status": "auto_logged", "message": message})


@node
async def llm_assessment_node(ctx: Context, node_input: Any):
    """Uses LLM to assess ESG policy risk."""
    description = ctx.state.get("description", "")
    co2 = ctx.state.get("estimated_co2_kg", 0.0)
    vendor_name = ctx.state.get("vendor_name", "Unknown")
    vendor_verified = ctx.state.get("vendor_verified", False)

    client = genai.Client()
    prompt = (
        f"You are an ESG Policy Risk Assessor. Review the following event for potential ESG policy risks.\n\n"
        f"Event Description: {description}\n"
        f"Estimated CO2 emissions: {co2} kg\n"
        f"Vendor/Department: {vendor_name}\n"
        f"Google Knowledge Graph Verification Status: {'Verified' if vendor_verified else 'NOT Verified / Not Found'}\n\n"
        f"Assess the ESG risk level (High/Medium/Low), identify specific risk factors, and provide a recommendation. "
        f"Format your response clearly using markdown."
    )

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL_NAME,
            contents=prompt,
        )
        risk_assessment = response.text
    except Exception as e:
        risk_assessment = f"Failed to perform LLM assessment: {e}"

    yield Event(
        content=types.Content(
            role="model",
            parts=[
                types.Part.from_text(
                    text=f"### ESG Risk Assessment\n\n{risk_assessment}"
                )
            ],
        ),
    )
    yield Event(
        output={"risk_assessment": risk_assessment},
        state={"risk_assessment": risk_assessment, "status": "assessed"},
    )


@node(rerun_on_resume=True)
async def hitl_approval_node(ctx: Context, node_input: Any):
    """Pauses execution via RequestInput for sustainability officer review."""
    if not ctx.resume_inputs or "officer_decision" not in ctx.resume_inputs:
        if ctx.state.get("security_flagged", False):
            msg = (
                f"🚨 SECURITY ALERT: Prompt injection detected!\n"
                f"Description: {ctx.state.get('description')}\n"
                f"Redacted categories: {ctx.state.get('redacted_categories')}\n"
                f"Sustainability Officer: Please review and type 'approve' or 'reject'."
            )
        else:
            msg = "Sustainability Officer: Please review the ESG Risk Assessment and type 'approve' or 'reject'."

        yield RequestInput(
            interrupt_id="officer_decision",
            message=msg,
        )
        return

    decision = ctx.resume_inputs["officer_decision"].strip().lower()
    status = "approved" if "approve" in decision else "rejected"

    yield Event(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=f"Decision recorded: {status.upper()}")],
        ),
    )
    yield Event(output={"status": status, "decision": decision}, state={"status": status})


edges = [
    Edge(from_node=START, to_node=parse_input),
    Edge(from_node=parse_input, to_node=extract_entity_and_verify),
    Edge(from_node=extract_entity_and_verify, to_node=triage_routing),
    Edge(from_node=triage_routing, to_node=auto_log_node, route="auto_log"),
    Edge(from_node=triage_routing, to_node=security_checkpoint, route="llm_assessment"),
    Edge(from_node=security_checkpoint, to_node=llm_assessment_node, route="clean"),
    Edge(from_node=security_checkpoint, to_node=hitl_approval_node, route="security_flagged"),
    Edge(from_node=llm_assessment_node, to_node=hitl_approval_node),
]

root_agent = Workflow(
    name="root_agent",
    edges=edges,
    description="ESG Carbon Footprint Compliance Agent Workflow",
)

app = App(
    root_agent=root_agent,
    name="app",
    resumability_config=ResumabilityConfig(is_resumable=True),
)
