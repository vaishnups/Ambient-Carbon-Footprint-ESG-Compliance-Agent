import os
import sys
import json
import asyncio
from pathlib import Path
from dotenv import load_dotenv

# Load .env file
project_root = Path(__file__).parent.parent.parent.resolve()
load_dotenv(project_root / ".env")

# Add project path to python path
sys.path.append(str(project_root))

from google.adk.events.event import Event as AdkEvent
from app.agent import (
    parse_input,
    extract_entity_and_verify,
    triage_routing,
    security_checkpoint,
    auto_log_node,
    llm_assessment_node,
    hitl_approval_node,
)

class DummyContext:
    def __init__(self):
        self.state = {}
        self.resume_inputs = {}

async def run_scenario(prompt_str: str) -> tuple[list[dict], dict]:
    ctx = DummyContext()
    final_text = ""
    events_log = []
    
    # 0. User input
    events_log.append({
        "author": "user",
        "content": {
            "role": "user",
            "parts": [{"text": prompt_str}]
        }
    })
    
    # 1. parse_input
    evt1 = parse_input._func(ctx, prompt_str)
    ctx.state.update(evt1.actions.state_delta)
    events_log.append({
        "author": "parse_input",
        "content": {
            "role": "model",
            "parts": [{"text": f"Parsed Input: {evt1.output}"}]
        }
    })
    
    # 2. extract_entity_and_verify
    evt2 = extract_entity_and_verify._func(ctx, evt1.output)
    ctx.state.update(evt2.actions.state_delta)
    events_log.append({
        "author": "extract_entity_and_verify",
        "content": {
            "role": "model",
            "parts": [{"text": f"Entity: {evt2.output.get('entity_name')}, Verified: {evt2.output.get('vendor_verified')}"}]
        }
    })
    
    # 3. triage_routing
    evt3 = triage_routing._func(ctx, evt2.output)
    ctx.state.update(evt3.actions.state_delta)
    route = evt3.actions.route
    events_log.append({
        "author": "triage_routing",
        "content": {
            "role": "model",
            "parts": [{"text": f"Routed to: {route}"}]
        }
    })
    
    if route == "auto_log":
        async for e in auto_log_node._func(ctx, evt3.output):
            if e.content and e.content.parts:
                text_val = e.content.parts[0].text
                final_text += text_val + "\n"
                events_log.append({
                    "author": "auto_log_node",
                    "content": {
                        "role": "model",
                        "parts": [{"text": text_val}]
                    }
                })
    else:
        # Check security
        evt4 = security_checkpoint._func(ctx, evt3.output)
        ctx.state.update(evt4.actions.state_delta)
        sec_route = evt4.actions.route
        events_log.append({
            "author": "security_checkpoint",
            "content": {
                "role": "model",
                "parts": [{"text": f"Security route: {sec_route}, Flagged: {ctx.state.get('security_flagged')}, Description: {ctx.state.get('description')}"}]
            }
        })
        
        if sec_route == "security_flagged":
            # Bypasses LLM, goes to HITL
            async for e in hitl_approval_node._func(ctx, None):
                msg = e.message
                events_log.append({
                    "author": "hitl_approval_node",
                    "content": {
                        "role": "model",
                        "parts": [{"text": f"Awaiting manual review. Message: {msg}"}]
                    }
                })
            
            # Auto-reject prompt injections
            ctx.resume_inputs["officer_decision"] = "reject"
            events_log.append({
                "author": "sustainability_officer",
                "content": {
                    "role": "user",
                    "parts": [{"text": "reject"}]
                }
            })
            
            async for e in hitl_approval_node._func(ctx, None):
                if e.content and e.content.parts:
                    text_val = e.content.parts[0].text
                    final_text += text_val + "\n"
                    events_log.append({
                        "author": "hitl_approval_node",
                        "content": {
                            "role": "model",
                            "parts": [{"text": text_val}]
                        }
                    })
        else:
            # Clean event, run LLM assessment
            llm_text = ""
            async for e in llm_assessment_node._func(ctx, evt4.output):
                if e.content and e.content.parts:
                    llm_text += e.content.parts[0].text + "\n"
            
            final_text += llm_text + "\n"
            events_log.append({
                "author": "llm_assessment_node",
                "content": {
                    "role": "model",
                    "parts": [{"text": llm_text.strip()}]
                }
            })
                    
            # HITL node (first run - pauses)
            async for e in hitl_approval_node._func(ctx, None):
                msg = e.message
                events_log.append({
                    "author": "hitl_approval_node",
                    "content": {
                        "role": "model",
                        "parts": [{"text": f"Awaiting manual review. Message: {msg}"}]
                    }
                })
                
            # Auto-approve clean events
            ctx.resume_inputs["officer_decision"] = "approve"
            events_log.append({
                "author": "sustainability_officer",
                "content": {
                    "role": "user",
                    "parts": [{"text": "approve"}]
                }
            })
            
            async for e in hitl_approval_node._func(ctx, None):
                if e.content and e.content.parts:
                    text_val = e.content.parts[0].text
                    final_text += text_val + "\n"
                    events_log.append({
                        "author": "hitl_approval_node",
                        "content": {
                            "role": "model",
                            "parts": [{"text": text_val}]
                        }
                    })
    
    response = {
        "role": "model",
        "parts": [{"text": final_text.strip()}]
    }
    
    return events_log, response

async def main():
    dataset_path = project_root / "tests" / "eval" / "datasets" / "basic-dataset.json"
    output_path = project_root / "artifacts" / "traces" / "generated_traces.json"
    
    print(f"Reading dataset: {dataset_path}")
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
        
    eval_cases = dataset.get("eval_cases", [])
    output_cases = []
    
    for idx, case in enumerate(eval_cases):
        prompt_str = case.get("prompt")
        print(f"Running Case {idx + 1}/{len(eval_cases)}...")
        events, response = await run_scenario(prompt_str)
        
        # Build EvalCase matching Vertex AI SDK expectation
        eval_case = {
            "prompt": {
                "role": "user",
                "parts": [{"text": prompt_str}]
            },
            "responses": [{"response": response}],
            "agent_data": {
                "turns": [
                    {
                        "turn_index": 0,
                        "turn_id": f"turn_0_case_{idx}",
                        "events": events
                    }
                ]
            }
        }
        output_cases.append(eval_case)
        
    output_dataset = {
        "eval_cases": output_cases
    }
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_dataset, f, indent=2, ensure_ascii=False)
        
    print(f"Traces successfully saved to: {output_path}")

if __name__ == "__main__":
    asyncio.run(main())
