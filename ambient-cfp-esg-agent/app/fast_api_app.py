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
# Disable cloud telemetry to prevent authentication crashes when running locally
os.environ["GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY"] = "false"

import contextlib
import base64
import json
import logging
from collections.abc import AsyncIterator

import google.auth
from a2a.server.tasks import InMemoryTaskStore
from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException
from google.adk.cli.fast_api import get_fast_api_app
from google.adk.runners import Runner
from google.genai import types

from app.app_utils import services
from app.app_utils.a2a import attach_a2a_routes
from app.app_utils.reasoning_engine_adapter import (
    attach_reasoning_engine_routes,
)
from app.app_utils.telemetry import (
    setup_agent_engine_telemetry,
    setup_telemetry,
)
from app.app_utils.typing import Feedback

# Setup standard python logging for console output
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

load_dotenv()
setup_telemetry()
setup_agent_engine_telemetry()

allow_origins = (
    os.getenv("ALLOW_ORIGINS", "").split(",") if os.getenv("ALLOW_ORIGINS") else None
)

AGENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Runner for the A2A path, sharing the same session/artifact services as the
    # adk_api and reasoning_engine paths (see services.py). Imported here so the
    # agent is built after env/telemetry setup.
    from app.agent import app as adk_app
    from app.agent import root_agent

    runner = Runner(
        app=adk_app,
        session_service=services.get_session_service(),
        artifact_service=services.get_artifact_service(),
        auto_create_session=True,
    )
    # Shared by the A2A path and the reasoning_engine adapter routes.
    app.state.runner = runner
    app.state.agent_app_name = adk_app.name
    await attach_a2a_routes(
        app,
        agent=root_agent,
        runner=runner,
        task_store=InMemoryTaskStore(),
        rpc_path=f"/a2a/{adk_app.name}",
    )
    yield


app: FastAPI = get_fast_api_app(
    agents_dir=AGENT_DIR,
    web=True,
    artifact_service_uri=services.ARTIFACT_SERVICE_URI,
    allow_origins=allow_origins,
    session_service_uri=services.SESSION_SERVICE_URI,
    otel_to_cloud=False,
    lifespan=lifespan,
)
app.title = "ambient-cfp-esg-agent"
app.description = "API for interacting with the Agent ambient-cfp-esg-agent"


# Proxy routes so the Vertex AI Console Playground (reasoning_engine SDK) can
# talk to this agent alongside the native adk_api routes.
attach_reasoning_engine_routes(app)


@app.post("/feedback")
def collect_feedback(feedback: Feedback) -> dict[str, str]:
    """Collect and log feedback."""
    logger.info(f"Feedback collected: {feedback.model_dump()}")
    return {"status": "success"}


@app.post("/pubsub")
async def handle_pubsub(request: Request):
    """Accepts Cloud Pub/Sub trigger messages and feeds them to the workflow."""
    try:
        body = await request.json()
    except Exception as e:
        logger.error(f"Error parsing request body: {e}")
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    message = body.get("message")
    if not message:
        logger.error("Missing 'message' field in Pub/Sub payload")
        raise HTTPException(status_code=400, detail="Missing 'message' field")

    data_b64 = message.get("data")
    if not data_b64:
        logger.error("Missing 'data' field in Pub/Sub message")
        raise HTTPException(status_code=400, detail="Missing 'data' field")

    try:
        data_str = base64.b64decode(data_b64).decode("utf-8")
        event_data = json.loads(data_str)
    except Exception as e:
        logger.error(f"Failed to decode or parse base64 data: {e}")
        raise HTTPException(status_code=400, detail="Invalid base64 or JSON data")

    subscription = body.get("subscription", "default-subscription")
    # Normalize: "projects/my-project/subscriptions/my-subscription" -> "my-subscription"
    short_subscription_name = subscription.split("/")[-1]

    logger.info(f"Received Pub/Sub message from subscription: {short_subscription_name}")
    logger.info(f"Decoded event data: {event_data}")

    runner = request.app.state.runner

    results = []
    try:
        async for event in runner.run_async(
            user_id="pubsub_trigger",
            session_id=short_subscription_name,
            new_message=types.Content(
                role="user",
                parts=[types.Part.from_text(text=json.dumps(event_data))]
            )
        ):
            # Extract content from yielded events for logging/response
            event_text = None
            if event.content and event.content.parts:
                event_text = event.content.parts[0].text

            results.append({
                "output": event.output,
                "content": event_text,
                "route": event.actions.route if event.actions else None,
                "state_delta": event.actions.state_delta if event.actions else None,
            })
            logger.info(f"Workflow Event: output={event.output}, route={event.actions.route if event.actions else None}")

    except Exception as e:
        logger.error(f"Error running workflow: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Workflow execution failed: {e}")

    return {
        "status": "triggered",
        "subscription": short_subscription_name,
        "results": results
    }


# Main execution
if __name__ == "__main__":
    import uvicorn

    # Stand up on port 8080 as requested
    uvicorn.run(app, host="0.0.0.0", port=8080)
