# MeMo-Model-POC – "Memory as a Model" on a laptop

A laptop-scale reproduction of **MeMo (Memory as a Model)**, arXiv 2605.15156, May 2026.
New knowledge is trained into a small, separate **MEMORY** model. A frozen **EXECUTIVE**
LLM answers questions by querying that memory model, instead of searching documents (RAG).

The POC compares five ways of answering questions about a small fictional knowledge base
(the fictional company "Zephyra Labs", so the base model cannot already know the answers):

| Method | What happens |
|---|---|
| `closed_book` | Executive alone, no knowledge source (lower bound) |
| `rag` | BM25 top-3 chunks pasted into the executive prompt |
| `memory_direct` | Ask the fine-tuned memory model directly |
| `memo` | MeMo 3-stage protocol: grounding → entity identification → answer synthesis |
| `hybrid` | Memory notes + RAG chunks, then executive synthesis |

It also measures **noise robustness**: look-alike distractor documents are added to the RAG
index, and with `--noise-study` a second memory model is trained on them. It measures
**forgetting** too: general-knowledge accuracy of the memory model before and after training,
and of the frozen executive.

## Results

The GitHub Actions workflow `.github/workflows/run-poc.yml` runs the full study on a CPU runner
on every push to `main` and commits the output to [`results/`](results/):
`results/results.md` (tables), `results/eval_details.jsonl` (every answer with its MeMo trace),
`results/run_log.txt`, and the training loss logs. The trained adapters are attached to the run
as the `memo-outputs` artifact. Re-run it with other settings from **Actions → Run MeMo POC →
Run workflow** (executive model, epochs, quick mode).

## Setup (Windows, PowerShell)

Python 3.10–3.12 recommended.

```powershell
cd memo-poc
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

(macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`, then the same pip lines.)

## Run

```powershell
python run_all.py --smoke                         # 1 min: tiny offline model, checks everything runs
python run_all.py --executive same --quick 3      # first real look, one 0.5B model in both roles
python run_all.py --noise-study                   # the full study (0.5B memory + 1.5B executive)
```

The first real run downloads Qwen2.5-0.5B-Instruct (~1 GB) and, unless `--executive same`,
Qwen2.5-1.5B-Instruct (~3 GB) from Hugging Face into your user cache.

**Rough time on a CPU-only laptop (estimates, not measured):** training is ~15k tokens per
epoch × 8 epochs, roughly 30–90 minutes depending on the CPU (a few minutes on an NVIDIA GPU,
which is used automatically if present). Evaluation is another 20–45 minutes with the 1.5B
executive. Use `--epochs 4` or `--quick 3` for a faster first pass. `--skip-train` re-runs only
the evaluation with the adapters already saved.

**RAM:** about 6 GB free for the default setup; about 3 GB with `--executive same`.

### Stronger executive via Ollama (optional, recommended)

The MeMo protocol depends on the executive's reasoning, and the paper used Qwen2.5-32B or
Gemini-3-Flash. If you have [Ollama](https://ollama.com):

```powershell
ollama pull qwen2.5:7b
python run_all.py --skip-train --executive ollama:qwen2.5:7b
```

## Outputs (in `outputs/`)

- `results.md` – accuracy tables, call counts, latency, training stats, retrieval diagnostic, forgetting check
- `results.json` – the same as data
- `eval_details.jsonl` – every question, prediction, and the full MeMo trace (sub-questions, memory notes)
- `train_qa.jsonl` – the generated reflection QA pairs the memory model was trained on
- `memory_adapter/` – the trained LoRA adapter (this *is* the "memory", ~70 MB), with `loss_log.json`

## How it maps to the paper

| Paper | This POC |
|---|---|
| Generator Qwen2.5-32B runs 5 steps over the corpus | `memo/generate_qa.py` runs the same 5 steps with rules over `data/facts.json` (offline, deterministic). `memo/generate_qa_llm.py` runs them with a local LLM over raw documents |
| ~0.7–1.6M QA pairs per benchmark | 231 QA pairs from 35 facts |
| Full SFT of Qwen2.5-14B, 3 epochs, lr 2e-5, loss on answer tokens | LoRA (r=32) on Qwen2.5-0.5B, 8 epochs, lr 2e-4, loss on answer tokens (`--full-finetune` available) |
| Executive Qwen2.5-32B / Gemini-3-Flash, frozen | Qwen2.5-1.5B (local) or any Ollama model, frozen |
| 3 stages, budgets 7 + 8 interactions | 3 stages, budgets 3 sub-questions + 2 follow-ups (`config.json`) |
| BrowseComp-Plus, NarrativeQA, MuSiQue | 24 held-out questions: 10 single-fact, 9 multi-hop, 5 entity + 8 general-knowledge |

## Use your own documents

```powershell
ollama pull qwen2.5:7b
python -m memo.generate_qa_llm --docs C:\path\to\docs --model qwen2.5:7b
python -m memo.train_memory
```

Then write `data/eval.json` with your own questions (same format) and copy your documents into
`data/corpus` so the RAG baseline indexes them, and run `python -m memo.evaluate`.

## Files

```
run_all.py                one command for the whole study
.github/workflows/        runs the study on GitHub Actions and commits results/
config.json               models and hyperparameters
data/corpus/              8 fictional documents (the knowledge to memorise)
data/distractors/         5 look-alike documents (noise study)
data/facts.json           structured facts behind the corpus (for the offline generator)
data/eval.json            held-out questions with accepted answers
memo/generate_qa.py       5-step reflection QA generation (offline)
memo/generate_qa_llm.py   5-step reflection QA generation with Ollama (your own docs)
memo/train_memory.py      memory model fine-tuning
memo/pipeline.py          executive, memory, BM25 RAG, MeMo protocol, hybrid
memo/evaluate.py          runs all methods, writes outputs/results.*
```
