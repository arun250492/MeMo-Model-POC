# MeMo POC results

- Executive (frozen): `Qwen/Qwen2.5-1.5B-Instruct`
- Memory model: `Qwen/Qwen2.5-0.5B-Instruct` + trained adapter
- Evaluation wall time: 2693.5 s

## Training

- QA pairs: 231 | mode: lora r=32 | epochs: 8 | steps: 232
- Trainable params: 17.6M of 494.0M
- Train time: 2723.9 s | saved size: 70.4 MB
- Loss: epoch-1 mean 1.559 -> final step 0.004

## Reflection QA generation

- 35 facts -> 257 generated -> 231 kept
- By step: {'5_crossdoc': 30, '2_consolidated': 81, '5_chain': 6, '1_direct': 81, '4_entity': 18, '1_indirect': 15}
- Dropped in verification: {'duplicate': 26}

## Accuracy on the knowledge questions (%)

| Method | Single-fact | Multi-hop | Entity | Overall | Avg s/question | Executive calls | Memory calls |
|---|---|---|---|---|---|---|---|
| closed_book | 0.0 | 0.0 | 0.0 | 0.0 | 2.17 | 1.0 | 0.0 |
| rag | 100.0 | 44.4 | 100.0 | 79.2 | 7.02 | 1.0 | 0.0 |
| memory_direct | 90.0 | 88.9 | 100.0 | 91.7 | 2.97 | 0.0 | 1.0 |
| memo | 90.0 | 100.0 | 100.0 | 95.8 | 38.05 | 3.21 | 3.83 |
| hybrid | 100.0 | 88.9 | 100.0 | 95.8 | 11.15 | 1.0 | 1.0 |
| rag_noisy | 100.0 | 44.4 | 100.0 | 79.2 | 7.19 | 1.0 | 0.0 |
| memo_noisy | 90.0 | 77.8 | 100.0 | 87.5 | 40.49 | 3.21 | 3.83 |

## RAG retrieval diagnostic: answer present in top-3 chunks (%)

| Index | Single-fact | Multi-hop | Entity | Overall |
|---|---|---|---|---|
| corpus only | 100.0 | 55.6 | 100.0 | 83.3 |
| corpus + distractors | 100.0 | 44.4 | 100.0 | 79.2 |

## Forgetting check: general-knowledge accuracy (%)

| Model | Accuracy |
|---|---|
| Executive (frozen, never trained) | 100.0 |
| Memory base model before training | 87.5 |
| Memory model after training | 62.5 |
