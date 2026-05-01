# AI Research Agent

Agentic pipeline that analyzes a job description and generates a prioritized learning plan using Claude's tool-calling API.

## What This Shows

- **Agentic loop** — runs until the model stops calling tools (not just one API call)
- **Tool calling** — three structured tools: extract skills → assess gap → generate plan
- **Structured outputs** — typed JSON schemas for each tool enforced by the API
- **Multi-step reasoning** — each tool result feeds into the next decision
- Anthropic SDK (`claude-haiku-4-5` for fast, cheap agent loops)

## How It Works

```
Job Description
      ↓
[Tool 1] extract_skills      → required + preferred skills list
      ↓
[Tool 2] assess_skill_gap    → priority + days-to-proficiency per skill
      ↓
[Tool 3] generate_study_plan → day-by-day schedule + interview tips
      ↓
Structured Report
```

The agent loop runs until `stop_reason == "end_turn"` — Claude decides when it's done, not the script.

## Run

```bash
pip install anthropic
export ANTHROPIC_API_KEY=your_key_here
python agent.py
```

## Modify

Change `TCS_JOB` at the bottom of `agent.py` to any job description.
Change `days_available` to adjust the study plan length.

## Why This Matters for TCS

TCS's job title is literally "Agentic AI Engineer." This project demonstrates:
- Building agentic systems (not just calling an LLM once)
- Designing tool schemas
- Handling multi-turn tool use loops
- Structuring LLM outputs for downstream use
