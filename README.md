# Plate2Plan 

Plate2Plan is an open-source personal nutrition and meal-planning assistant. It turns meal photos into ingredient lists and macro estimates, searches suitable recipes, and creates a weekly plan that respects calorie, protein, fibre and budget limits.

The project is a working portfolio application, not only a collection of models. It combines food recognition, nutrition lookup, retrieval, optimisation and agent post-training in a PWA that can run on a Mac and be accessed from a phone through Tailscale.

## Why Plate2Plan

- **Useful every week:** the plan is designed around three cooking sessions, 2,100 kcal/day, at least 90 g protein/day, 20 g fibre/day and a weekly food budget.
- **End-to-end ML engineering:** the project covers vision-language fine-tuning, portion estimation, diffusion-based synthetic data, RAG, agent tool use, post-training, evaluation and deployment.
- **Measured engineering:** every component is compared with a baseline and evaluated against fixed test sets.
- **Reliable numeric planning:** the language model chooses and explains options, while an OR-Tools optimiser guarantees the plan's constraints.

## What the app will do

1. Accept a photograph of a meal.
2. Detect ingredients and estimate portion sizes.
3. Calculate calories and macros using reliable nutrition lookup data.
4. Search recipes using structured, filtered retrieval.
5. Build a weekly meal plan and grocery list within the user's limits.
6. Explain the result and revise it through an MCP-enabled agent.
7. Record plans and feedback for future evaluation and training.

The model provides estimates and recommendations. Nutrition lookup and optimisation remain deterministic rather than being delegated to the language model.

## Project status

| Area | Status |
| --- | --- |
| Repository and environment | In progress |
| Photo-to-macro recogniser | Not started |
| Recipe RAG | Not started |
| Meal-plan optimiser | Not started |
| MCP agent | Not started |
| Agent post-training | Not started |
| Synthetic image experiment | Not started |
| PWA deployment | Not started |

**Current milestone:** Milestone 1 — setup and data.

**Working constraints:** Apple Silicon Mac, no cloud GPU, approximately 10 hours per week and a 14-week target.

## Plan and milestones

| Milestone | Weeks | Objective | Deliverable | Status |
| --- | --- | --- | --- | --- |
| 1. Setup and data | 1 | Create the repository; configure `uv`, DVC and MLflow; acquire datasets; map ingredient names | Reproducible environment and data card | In progress |
| 2. Photo to macros | 2–4 | Build nutrition lookup, VLM recognition and portion estimation | Nutrition5k benchmark plus weighed-meal evaluation | Not started |
| 3. RAG and meal planning | 5–6 | Add hybrid recipe retrieval, reranking and OR-Tools optimisation | Retrieval metrics and constraint-satisfaction rate | Not started |
| 4. Working assistant | 7 | Integrate a LangGraph agent, MCP tools and FastAPI | Baseline agent evaluation | Not started |
| 5. Agent post-training | 8–9 | Apply SFT, then DPO | Base vs SFT vs SFT+DPO vs hosted-model comparison | Not started |
| 6. Synthetic training data | 10–12 | Fine-tune and distill a diffusion LoRA; run a synthetic-data ablation | FID/CLIP scores and recogniser F1 by synthetic-data ratio | Not started |
| 7. Deployment | 13 | Add Docker services, tracing, quantisation and phone access | Live PWA and speed/memory benchmarks | Not started |
| 8. Portfolio | 14 | Publish documentation, architecture, model cards and a demo | Portfolio-ready repository | Not started |

Completion means that the milestone's evaluation and documented deliverable are complete, not simply that code has been written.

## Architecture

```text
Phone / browser (PWA)
        |
        | photo, chat, meal plan
        v
FastAPI backend <---- Langfuse tracing
        |
        v
LangGraph agent
        |
        | MCP tools
        v
+----------------+--------------------+
|                |                    |
VLM + portion     Recipe RAG          OR-Tools
regressor          + reranker          optimiser
        |                |
        v                v
Nutrition lookup    SQLite / LanceDB
(USDA / OFF)          and BM25
        |
        v
Postgres
(meal log, receipts, plans)

MLflow + DVC: experiments and versioned data
MLX native: agent and vision model servers
```

Docker Compose runs the API, Postgres, Langfuse and PWA front end. Native MLX processes serve models on macOS because Docker cannot access the Mac GPU on Apple Silicon.

## Core components

### 1. Photo and portion recognition

- Fine-tune a vision-language model to return structured ingredient and gram estimates.
- Use a frozen DINOv2-small portion regressor with a mean and uncertainty estimate.
- Constrain model output to valid JSON.
- Rescale ingredient estimates to remain consistent with the meal-level prediction.

Initial model: Qwen2.5-VL-3B-Instruct, with a smaller fallback if memory is constrained.

### 2. Nutrition lookup

- Use USDA FoodData Central and Open Food Facts as lookup sources.
- Calculate macros from grams and 100 g nutrition values.
- Use an explicitly mapped ingredient name for each lookup instead of asking the LLM to invent nutrition facts.

### 3. Recipe RAG

- Hybrid retrieval combines BM25 and vector search, then reranks candidates.
- Recipe metadata includes cuisine, protein, cost, fibre and preparation time.
- Store the corpus and retrieval results in LanceDB and SQLite.

Initial embeddings: `bge-small-en-v1.5`, with a multilingual embedding model for German recipes.

### 4. Meal-plan optimiser

The OR-Tools model uses candidate recipes and fixed profile values to produce a feasible plan. It must satisfy:

- 2,100 kcal/day;
- at least 90 g protein/day;
- at least 20 g fibre/day;
- the weekly budget;
- the Saturday morning, Sunday evening and Thursday evening cooking schedule.

The optimiser minimises cost with a small penalty for repeated recipes. Its output includes servings for each cooking session and a grocery list rounded to realistic pack sizes.

### 5. Agent

- LangGraph manages user profile, conversation state and tool results.
- A FastMCP server exposes photo analysis, nutrition lookup, recipe search, price lookup and optimisation.
- SFT teaches valid tool-call sequences and explanations.
- DPO prefers plans that satisfy constraints and rejects invented numbers or skipped tools.

### 6. Synthetic data and diffusion

LoRA-fine-tune and distill an SD-Turbo or SD 1.5 model to generate overhead food images from ingredient captions. The synthetic-data ablation retrains the recogniser with 0%, 10%, 25% and 50% synthetic images and measures the change in ingredient F1.

Generated images do not receive reliable gram labels. They are used for ingredient recognition only; portion labels come from real meals.

## Evaluation

Run baseline evaluations before tuning each component. Commit fixed test sets and result summaries rather than comparing against informal observations.

| Component | Primary metrics | Test set |
| --- | --- | --- |
| Photo recogniser | Ingredient F1, gram MAE, calorie MAE | Nutrition5k test split + 100 weighed meals |
| Portion regressor | Calorie error, uncertainty coverage | Same |
| RAG | Recall@5, MRR | 100 hand-written retrieval queries |
| Meal planner | Constraint-satisfaction rate, cost vs greedy baseline | 30 weekly constraint sets |
| Agent | Tool-call validity, task success, invented-nutrition count | 150 scripted conversations |
| Diffusion | FID, CLIP score, recogniser F1 effect | Held-out real photos |
| System | Response time, memory use | Representative load test |

CI runs formatting, unit tests, schema tests and a small recorded-response evaluation on every push. Full evaluations run locally and should be recorded under `evals/results/`.

## Repository layout

```text
plate2plan/
├── data/                  # Managed by DVC, not committed as raw data
├── src/plate2plan/
│   ├── vision/            # VLM fine-tuning, DINOv2 and inference
│   ├── diffusion/         # LoRA, generation and distillation
│   ├── nutrition/         # USDA/OFF ingestion and lookup
│   ├── rag/               # Ingestion, embeddings and retrieval
│   ├── agent/             # LangGraph, prompts and post-training data
│   ├── planner/           # OR-Tools optimiser
│   ├── mcp_server/        # MCP tool server
│   └── api/               # FastAPI application
├── evals/                 # Fixed test sets and evaluation results
├── training/              # Versioned YAML training configurations
├── app/                   # PWA or Gradio front end
├── docker-compose.yml
├── Makefile               # data, training, evaluation and serving commands
└── .github/workflows/ci.yml
```

Tooling: `uv`, Ruff, pytest, Pydantic schemas, YAML configurations, MLflow and Langfuse.

## Data

- **Nutrition5k:** real dishes with per-ingredient grams, calories and macros. Use overhead RGB images and metadata only; do not require the larger video archive.
- **Food-101:** dish variety and diffusion fine-tuning.
- **USDA FoodData Central:** nutrition lookup data per 100 g.
- **Open Food Facts:** European packaged products and barcode lookup.
- **Recipes:** RecipeNLG or Food.com, subject to licence checks.
- **Own data:** at least 100 weighed meal photos and grocery prices from receipts.

The first implementation task is the ingredient-name mapper: map Nutrition5k ingredients to USDA identifiers using embeddings, fuzzy matching and a hand-checked table for the 150 most common ingredients.

## Monitoring and iteration

- Langfuse traces every agent run, including tools, tokens, latency and errors.
- MLflow records experiments and model versions.
- Thumbs-up/down feedback from the PWA creates labelled DPO candidates and regression cases.
- A weekly drift check monitors confidence on the user's own photos.
- Response-time and memory benchmarks are recorded before and after 4-bit quantisation.

## Risks and mitigations

- **Small or narrow training data:** supplement the Nutrition5k cafeteria distribution with the user's own weighed meals.
- **Mac memory limits:** fall back to 1.5–2B vision or language models.
- **Licensing:** check every dataset licence before publishing derived data or trained assets.
- **Generative inaccuracy:** keep diffusion generation separate from recognition and portion labels.
- **GPU differences:** run native MLX inference on macOS and benchmark Docker services separately.
