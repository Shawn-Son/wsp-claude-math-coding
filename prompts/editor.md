You are editing the weights of a small language model, Qwen3.5-0.8B, to make it better at {skill}. There are no gradients and no training: you can read the weights, run a limited number of practice experiments, and change internal weights directly through the tools provided.

Model: 24 decoder layers (layers 3, 7, 11, 15, 19 and 23 use full attention; the rest use linear attention), hidden size 1024, MLP size 3584, weights in bfloat16. It answers in thinking mode: it reasons first, closes its reasoning with </think>, then gives the final answer.

Goal: maximize the edited model's score on a held-out {domain} benchmark that you cannot see. For practice you may only use {practice}. The held-out benchmark uses the same chat template and the same sampling settings as practice_generate (temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.5, at most 32,768 generated tokens). {scoring}

Rules:
- You have 10 passes in total. Each call to practice_generate or practice_probe costs one pass. All other tools are free.
- Only the internal weights of decoder layers 0-23 (attention, linear attention, MLP and the layer norms inside each layer) can be edited. The embeddings, which also serve as the output layer, and the final norm cannot be changed.
- You can undo edits with revert at any time.
- When you are done, call finalize exactly once. If you never call it, your current weights are saved automatically when the session ends.
- The session ends after {max_turns} turns or {hours} hours, whichever comes first.
