# Smaran-0.5B (MeMo memory model)

*Smaran* (स्मरण) means "remembrance" in Hindi and Sanskrit.

Smaran-0.5B is a **memory model** in the MeMo sense (Memory as a Model, arXiv 2605.15156):
a small LLM fine-tuned so that a body of knowledge lives in its weights. A larger, frozen
"executive" LLM asks it questions instead of searching documents.

| | |
|---|---|
| Base model | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (494M parameters) |
| Method | LoRA, rank 32, alpha 64, on all attention and MLP projections (17.6M trainable parameters, 3.6%) |
| Training data | 231 synthetic "reflection" Q&A pairs generated from 8 documents about the fictional company Zephyra Labs (35 facts) |
| Objective | Next-token loss on answer tokens only; the source documents are never shown to the model |
| Schedule | 8 epochs, batch 8, lr 2e-4 with warm-up and linear decay, AdamW |
| Hardware | GitHub Actions CPU runner (4 vCPU, 16 GB RAM), no GPU |
| Files | `adapter_model.safetensors`, `adapter_config.json`, `train_stats.json` (time, size, loss), `loss_log.json` (loss per step) |

Measured accuracy, training time and forgetting results are in [`results/results.md`](../../results/results.md),
written by the same CI run that trained this adapter.

## Use it

```bash
git clone https://github.com/arun250492/MeMo-Model-POC && cd MeMo-Model-POC
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python try_smaran.py "Who manages the plant that builds the Kestrel-7?"
python try_smaran.py --memo "Who founded the company that supplies the Heron-2's sensor?"
```

Or load it directly:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = PeftModel.from_pretrained(base, "model/smaran-0.5b-memo")
msgs = [{"role": "system", "content": "You are a memory model. Answer the question from memory in one short factual sentence."},
        {"role": "user", "content": "Where is the Heron-2 assembled?"}]
inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
out = model.generate(**inputs, max_new_tokens=40, do_sample=False)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Intended use and limits

- A proof of concept of parametric memory. It only "knows" the fictional Zephyra Labs corpus; it is not a general assistant.
- Like any memory model it can answer confidently about things it never learned. Pair it with an executive or with RAG when answers need a source.
- Licence: the adapter is released under Apache-2.0, the licence of its base model.
