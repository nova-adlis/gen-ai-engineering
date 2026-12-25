# Generative AI Engineering 
## The Certification Study Guide

**How this works:** 8 weeks x 5 days = **40 lessons**. One lesson per day, each a standalone markdown file in `week-N/`. Lessons are generated one at a time — type **`next`** to get the next one. Lab code lives in `labs/`.

Levels: **Level I – AI Engineering Associate** (weeks 1–5, build and implement) and **Level II – AI Engineering Professional** (weeks 6–8, architect, operate, govern). Vendor-neutral throughout (OpenAI, Anthropic, Gemini, Llama, Mistral, DeepSeek; LangGraph, CrewAI, AutoGen; MLflow; MCP).


## Exam domain weights → lesson allocation

| Domain | Weight | Lessons (of 40) |
|---|---:|---:|
| AI Foundations | 15% | 6 |
| Prompt Engineering | 10% | 4 |
| RAG Engineering | 25% | 10 |
| Fine-Tuning & Model Adaptation | 20% | 8 |
| Agentic AI Engineering (incl. MCP) | 20% | 8 |
| LLMOps | 5% | 2 |
| Architecture & Governance (incl. evaluation, security, FinOps) | 5% | 2 |

Domain 6 (AI Application Engineering: OpenAI / Anthropic / Gemini APIs, chatbots, workflow automation) is not a separate block; it is practised inside every lab.

## Syllabus (Book lesson map)

<p align="center">
  <img src="assets/cover.png" alt="Logo" width="500">
</p>


### Week 1 — AI Foundations
|Week-Day|Chapter| Lesson | |
|---|---|---|---|
|week1-day1| 1 | The AI spectrum: AI → ML → DL → Generative AI → Foundation Models | |
|week1-day2| 2 | Tokens, tokenization and context windows | 
|week1-day3| 3 | Embeddings and vector similarity | 
|week1-day4| 4 | Transformer architecture and attention | 
|week1-day5| 5 | LLMs vs SLMs vs multimodal models; training stages (pretrain → SFT → RLHF)| 

### Week 2 — Foundations wrap-up + Prompt Engineering
|Week-Day|Chapter| Lesson | |
|---|---|---|---|
|week2-day1| 6 | Inference, sampling parameters, model selection | |
|week2-day2| 7 | Zero-shot, few-shot, role and structured/XML prompting | |
|week2-day3| 8 | Chain of Thought, ReAct, Tree of Thoughts, self-reflection | |
|week2-day4| 9 | Structured outputs and JSON schemas | |
|week2-day5| 10 | Prompt testing and optimization | |

### Week 3 — RAG I
|Week-Day|Chapter| Lesson | |
|---|---|---|---|
|week3-day1| 11 | RAG concepts and architectures | |
|week3-day2| 12 | Document processing and chunking | |
|week3-day3| 13 | Embeddings, vector stores, semantic search | |
|week3-day4| 14 | Hybrid search (BM25 + vectors) and reranking| |
|week3-day5| 15 | Build a first end-to-end RAG app | |

### Week 4 — RAG II
|Week-Day|Chapter| Lesson | |
|---|---|---|---|
|week4-day1| 16 | Metadata management and filtering| |
|week4-day2| 17 | Retrieval optimization (query rewriting, HyDE, multi-query) | |
|week4-day3| 18 | Knowledge graphs / GraphRAG | |
|week4-day4| 19 | RAG evaluation (faithfulness, context precision/recall) | |
|week4-day5| 20 | Enterprise search and production RAG | |

### Week 5 — Fine-Tuning I
|Week-Day|Chapter| Lesson | |
|---|---|---|---|
|week5-day1| 21 | When to fine-tune: decision framework (prompt vs RAG vs FT vs agents) | |
|week5-day2| 22 | SFT, instruction tuning, domain adaptation | |
|week5-day3| 23 | LoRA, QLoRA, PEFT, adapters | |
|week5-day4| 24 | Dataset engineering: creation, labeling, quality, curation| |
|week5-day5| 25 | Synthetic data generation| |

### Week 6 — Fine-Tuning II + Agents I
|Week-Day|Chapter| Lesson | |
|---|---|---|---|
|week6-day1| 26 | Evaluation: benchmarks, human eval, regression tests, model comparison| |
|week6-day2| 27 | Model serving, versioning, rollbacks | |
|week6-day3| 28 | Hybrid architectures and trade-off matrices| |
|week6-day4| 29 | Agents, tool calling and function calling| |
|week6-day5| 30 | Agent planning and memory | |

### Week 7 — Agents II
|Week-Day|Chapter| Lesson | |
|---|---|---|---|
|week7-day1| 31 | LangGraph fundamentals (state, nodes, edges)| |
|week7-day2| 32 | Routing, supervisors, reflection, critic patterns | |
|week7-day3| 33 | Multi-agent systems and agent communication (LangGraph, CrewAI, AutoGen) | |
|week7-day4| 34 | Agent evaluation | |
|week7-day5| 35 | MCP: clients, servers, tools, resources, prompts | |

### Week 8 — LLMOps, Governance, Exam readiness
|Week-Day|Chapter| Lesson | |
|---|---|---|---|
|week8-day1| 36 | MCP server build + agent integration (Agentic domain closer) | |
|week8-day2| 37 | Observability: MLflow, OpenTelemetry, monitoring, drift, hallucination| |
|week8-day3| 38 | Lifecycle and cost: versioning, CI/CD, routing, caching, token optimization| |
week8-day4| 39 | Security, evaluation and governance: prompt injection, red teaming, responsible AI, FinOps | |
|week8-day5| 40 | Enterprise architecture capstone + exam readiness matrix | |

## Book Standard lesson template

1. Learning objectives · 
2. Concepts with simple examples · 
3. Common misconceptions · 
4. Exam traps · 
5. Hands-on lab (commented code) · 
6. Practice questions · 
7. Key takeaways

Later lessons add architecture scenarios, failure modes, and tool lists as the domain demands.
