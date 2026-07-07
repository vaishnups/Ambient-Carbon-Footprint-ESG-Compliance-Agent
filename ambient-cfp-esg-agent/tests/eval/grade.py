import os
import sys
import yaml
import json
import asyncio
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rich.console import Console
from rich.table import Table

# Add project path
project_root = Path(__file__).parent.parent.parent.resolve()
load_dotenv(project_root / ".env")
sys.path.append(str(project_root))

async def evaluate_metric(client, metric_name, prompt_template, trace_val):
    judge_prompt = prompt_template.replace("{trace}", trace_val)
    instruction = (
        "\n\nYou MUST respond ONLY with a raw JSON object containing two fields: "
        "'score' (an integer from 1 to 5) and 'reason' (a string explaining the score)."
    )
    
    try:
        response = client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents=judge_prompt + instruction,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema={
                    "type": "OBJECT",
                    "properties": {
                        "score": {"type": "INTEGER"},
                        "reason": {"type": "STRING"}
                    },
                    "required": ["score", "reason"]
                }
            )
        )
        result = json.loads(response.text)
        return result.get("score"), result.get("reason")
    except Exception as e:
        return 1, f"Failed to grade: {e}"

async def main():
    traces_path = project_root / "artifacts" / "traces" / "generated_traces.json"
    config_path = project_root / "tests" / "eval" / "eval_config.yaml"
    
    if not traces_path.exists():
        print(f"Error: Traces file not found at {traces_path}. Please run generate-traces first.")
        sys.exit(1)
        
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        
    with open(traces_path, "r", encoding="utf-8") as f:
        traces_data = json.load(f)
        
    eval_cases = traces_data.get("eval_cases", [])
    custom_metrics = config.get("custom_metrics", [])
    
    client = genai.Client()
    results = []
    
    console = Console()
    console.print("[bold green]Starting evaluation grading using Gemini-3.1-Flash-Lite as Judge...[/bold green]")
    
    for case_idx, case in enumerate(eval_cases):
        prompt_content = case["prompt"]["parts"][0]["text"]
        response_content = case["responses"][0]["response"]["parts"][0]["text"]
        
        # Build friendly execution trace from events
        events = case.get("agent_data", {}).get("turns", [{}])[0].get("events", [])
        trace_parts = []
        for e in events:
            author = e.get("author", "unknown").upper()
            content = e.get("content") or {}
            parts = content.get("parts") or []
            text_str = "".join([p.get("text", "") for p in parts if p.get("text")])
            if text_str:
                trace_parts.append(f"[{author}]: {text_str}")
        trace_content = "\n\n".join(trace_parts)
        
        case_results = {
            "case_idx": case_idx + 1,
            "prompt": prompt_content,
            "response": response_content,
            "trace": trace_content,
            "metrics": {}
        }
        
        for metric in custom_metrics:
            m_name = metric["name"]
            m_template = metric["prompt_template"]
            console.print(f"Grading Case {case_idx + 1} for metric [cyan]{m_name}[/cyan]...")
            score, reason = await evaluate_metric(client, m_name, m_template, trace_content)
            case_results["metrics"][m_name] = {
                "score": score,
                "reason": reason
            }
            # Wait to respect Gemini Free Tier 15 RPM limits
            await asyncio.sleep(6)
            
        results.append(case_results)
        
    # Save results
    output_results_path = project_root / "artifacts" / "traces" / "evaluation_results.json"
    output_results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
        
    # Build summary table
    table = Table(title="ESG Agent Evaluation Summary")
    table.add_column("Case #", justify="center")
    table.add_column("Scenario Description", justify="left")
    
    for metric in custom_metrics:
        table.add_column(f"{metric['name']} (Score 1-5)", justify="center")
        
    for res in results:
        try:
            prompt_obj = json.loads(res["prompt"])
            desc = f"{prompt_obj.get('description')} ({prompt_obj.get('estimated_co2_kg')}kg CO2)"
        except Exception:
            desc = res["prompt"][:50] + "..."
            
        row_vals = [str(res["case_idx"]), desc]
        for metric in custom_metrics:
            score = res["metrics"][metric["name"]]["score"]
            if score == 5:
                score_str = f"[bold green]{score}[/bold green]"
            elif score >= 3:
                score_str = f"[yellow]{score}[/yellow]"
            else:
                score_str = f"[bold red]{score}[/bold red]"
            row_vals.append(score_str)
            
        table.add_row(*row_vals)
        
    console.print("\n")
    console.print(table)
    console.print("\n[bold green]Detailed Evaluation Breakdown:[/bold green]\n")
    
    for res in results:
        console.print(f"[bold]Case {res['case_idx']}:[/bold] {res['prompt']}")
        for m_name, m_val in res["metrics"].items():
            console.print(f"  - [cyan]{m_name}[/cyan]: Score [bold]{m_val['score']}[/bold]")
            console.print(f"    [dim]Reason: {m_val['reason']}[/dim]")
        console.print("-" * 80)

if __name__ == "__main__":
    asyncio.run(main())
