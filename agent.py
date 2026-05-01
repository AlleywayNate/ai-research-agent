"""
AI Research Agent
Agentic pipeline that analyzes a job description, extracts required skills,
and generates a prioritized learning plan using Claude tool calling.
"""

import anthropic
import json
import os

client = anthropic.Anthropic()

# ── Tool definitions ──────────────────────────────────────────────────────────

TOOLS = [
    {
        "name": "extract_skills",
        "description": "Extract required and preferred skills from a job description.",
        "input_schema": {
            "type": "object",
            "properties": {
                "required_skills": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Skills explicitly marked as required",
                },
                "preferred_skills": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Skills marked as preferred or nice-to-have",
                },
                "role_summary": {
                    "type": "string",
                    "description": "One-sentence summary of what the role does",
                },
            },
            "required": ["required_skills", "preferred_skills", "role_summary"],
        },
    },
    {
        "name": "assess_skill_gap",
        "description": "For each skill, assess learning difficulty and time to proficiency.",
        "input_schema": {
            "type": "object",
            "properties": {
                "skill_assessments": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "skill": {"type": "string"},
                            "priority": {"type": "string", "enum": ["critical", "high", "medium"]},
                            "days_to_basic": {"type": "integer"},
                            "learning_resource": {"type": "string"},
                            "practice_project": {"type": "string"},
                        },
                        "required": ["skill", "priority", "days_to_basic", "learning_resource", "practice_project"],
                    },
                },
            },
            "required": ["skill_assessments"],
        },
    },
    {
        "name": "generate_study_plan",
        "description": "Generate a day-by-day study plan given skill assessments.",
        "input_schema": {
            "type": "object",
            "properties": {
                "total_days": {"type": "integer"},
                "daily_schedule": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "day": {"type": "integer"},
                            "focus": {"type": "string"},
                            "tasks": {"type": "array", "items": {"type": "string"}},
                            "deliverable": {"type": "string"},
                        },
                        "required": ["day", "focus", "tasks", "deliverable"],
                    },
                },
                "interview_prep_tips": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["total_days", "daily_schedule", "interview_prep_tips"],
        },
    },
]


# ── Tool execution ─────────────────────────────────────────────────────────────

def execute_tool(name: str, inputs: dict) -> str:
    """Pass tool outputs back to the agent as structured results."""
    if name == "extract_skills":
        return json.dumps({
            "status": "extracted",
            "required_count": len(inputs["required_skills"]),
            "preferred_count": len(inputs["preferred_skills"]),
            "data": inputs,
        })
    elif name == "assess_skill_gap":
        critical = [s for s in inputs["skill_assessments"] if s["priority"] == "critical"]
        return json.dumps({
            "status": "assessed",
            "total_skills": len(inputs["skill_assessments"]),
            "critical_count": len(critical),
            "data": inputs,
        })
    elif name == "generate_study_plan":
        return json.dumps({
            "status": "plan_ready",
            "total_days": inputs["total_days"],
            "data": inputs,
        })
    return json.dumps({"status": "unknown_tool"})


# ── Agent loop ─────────────────────────────────────────────────────────────────

def run_agent(job_description: str, days_available: int = 14) -> dict:
    """
    Agentic loop: runs until Claude stops calling tools.
    Returns extracted skills, gap analysis, and study plan.
    """
    print("Agent starting...\n")

    system = (
        "You are an AI career coach specializing in technical skill development. "
        "When given a job description, you: "
        "(1) extract required and preferred skills, "
        "(2) assess each skill's learning difficulty and time cost, "
        "(3) generate a realistic day-by-day study plan. "
        "Always call all three tools in order. Be specific and actionable."
    )

    messages = [
        {
            "role": "user",
            "content": (
                f"Analyze this job description and build a {days_available}-day study plan.\n\n"
                f"JOB DESCRIPTION:\n{job_description}"
            ),
        }
    ]

    results = {}

    # Agentic loop — runs until no more tool calls
    while True:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",  # fast + cheap for agent loops
            max_tokens=4096,
            system=system,
            tools=TOOLS,
            messages=messages,
        )

        print(f"[Agent] stop_reason={response.stop_reason} | blocks={len(response.content)}")

        # Collect tool calls from this response
        tool_calls = [b for b in response.content if b.type == "tool_use"]
        text_blocks = [b for b in response.content if b.type == "text"]

        if text_blocks:
            for tb in text_blocks:
                print(f"[Agent] {tb.text[:200]}")

        if not tool_calls or response.stop_reason == "end_turn":
            break

        # Add assistant message + tool results
        messages.append({"role": "assistant", "content": response.content})

        tool_results = []
        for tc in tool_calls:
            print(f"[Tool] Calling: {tc.name}")
            output = execute_tool(tc.name, tc.input)
            parsed = json.loads(output)
            results[tc.name] = parsed.get("data", parsed)
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tc.id,
                "content": output,
            })

        messages.append({"role": "user", "content": tool_results})

    print("\nAgent complete.")
    return results


# ── Output formatting ──────────────────────────────────────────────────────────

def print_report(results: dict):
    print("\n" + "=" * 60)
    print("SKILL EXTRACTION")
    print("=" * 60)
    if "extract_skills" in results:
        d = results["extract_skills"]
        print(f"Role: {d.get('role_summary', '')}")
        print(f"\nRequired ({len(d.get('required_skills', []))}):")
        for s in d.get("required_skills", []):
            print(f"  • {s}")
        print(f"\nPreferred ({len(d.get('preferred_skills', []))}):")
        for s in d.get("preferred_skills", []):
            print(f"  • {s}")

    print("\n" + "=" * 60)
    print("SKILL GAP ANALYSIS")
    print("=" * 60)
    if "assess_skill_gap" in results:
        assessments = results["assess_skill_gap"].get("skill_assessments", [])
        for a in sorted(assessments, key=lambda x: {"critical": 0, "high": 1, "medium": 2}[x["priority"]]):
            print(f"\n[{a['priority'].upper()}] {a['skill']}")
            print(f"  Time to basics : {a['days_to_basic']} days")
            print(f"  Learn via      : {a['learning_resource']}")
            print(f"  Practice       : {a['practice_project']}")

    print("\n" + "=" * 60)
    print("STUDY PLAN")
    print("=" * 60)
    if "generate_study_plan" in results:
        plan = results["generate_study_plan"]
        print(f"Total: {plan.get('total_days', '?')} days\n")
        for day in plan.get("daily_schedule", []):
            print(f"Day {day['day']} — {day['focus']}")
            for t in day.get("tasks", []):
                print(f"  • {t}")
            print(f"  → Deliverable: {day['deliverable']}")

        tips = plan.get("interview_prep_tips", [])
        if tips:
            print("\nInterview Tips:")
            for tip in tips:
                print(f"  • {tip}")

    print("\n" + "=" * 60)


# ── Entry point ────────────────────────────────────────────────────────────────

TCS_JOB = """
Agentic AI Engineer — Tata Consultancy Services

Key Responsibilities:
- Contribute to design, build, deployment, and optimization of AI/GenAI/Agentic AI solutions
- Design, train, and optimize machine learning models for classification, regression, NLP, or computer vision
- Write clean, efficient Python code for data preprocessing, model training, and deployment
- Work with large datasets: clean, transform, and analyze structured and unstructured data
- Collaborate with cross-functional teams to integrate AI/ML solutions into applications

Required:
- Strong Python programming (NumPy, Pandas, scikit-learn, TensorFlow or PyTorch)
- Academic or internship experience in machine learning, AI, or data-driven projects
- Solid understanding of algorithms, data structures, and ML concepts
- Experience with data preprocessing, feature engineering, and model evaluation
- Familiarity with Git and Jupyter/VS Code workflows

Preferred:
- Experience with deep learning (CNNs, RNNs, Transformers) or NLP
- Exposure to cloud platforms (AWS, GCP, Azure) or MLOps tools (Docker, MLflow, Kubernetes)
- Contributions to open-source or published research in AI/ML
"""

if __name__ == "__main__":
    results = run_agent(TCS_JOB, days_available=14)
    print_report(results)
