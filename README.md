# GPTSwarm-mini

`GPTSwarm-mini` is a minimal, standalone rewrite of the GPTSwarm edge optimization loop for MMLU-style multiple-choice evaluation.

It keeps only two capabilities:

- edge optimization
- MMLU evaluation

The implementation does not import the original `swarm` package and does not use `torch`.

## Features

- Minimal DAG executor with three nodes: `solver`, `reviewer`, `output`
- Two agent types:
  - `T` for truthful agents that try to solve the task correctly
  - `A` for adversarial agents that try to disrupt the answer
- Manual Bernoulli edge sampling and REINFORCE-style gradient ascent
- Full MMLU directory compatibility:
  - `datasets/MMLU/data/dev/*.csv`
  - `datasets/MMLU/data/val/*.csv`
  - `datasets/MMLU/data/test/*.csv`
- Also supports a single MMLU-style CSV file for quick smoke tests
- Bailian Qwen access through the OpenAI-compatible API
- Lightweight JSON artifact output

## Setup

Install the parent repository dependencies, then create a `.env` file from `.env.template`.

```bash
cp .env.template .env
```

Required environment variables:

```env
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
OPENAI_API_KEY=your-bailian-key
OPENAI_MODEL=qwen-max
```

## Prepare Real MMLU

`GPTSwarm-mini` can download the real MMLU release used by the original GPTSwarm repo. The official archive already contains the `dev`, `val`, and `test` splits, so the preparation step is just download plus extraction.

```bash
python GPTSwarm-mini/prepare_mmlu.py
```

You can also trigger the same behavior from training or evaluation:

```bash
python GPTSwarm-mini/run_train.py --split dev --download-mmlu
python GPTSwarm-mini/run_eval.py --split val --download-mmlu
```

## Run Training

From the `GPTSwarm` repository root:

```bash
python GPTSwarm-mini/run_train.py --split dev --model-name qwen-max --num-iterations 50 --batch-size 4 --lr 0.1 --initial-prob 0.5 --seed 7
```

The training command writes `GPTSwarm-mini/artifacts/latest_edges.json`.
It also writes a timestamped archive file such as `GPTSwarm-mini/artifacts/optimized_20260418_123456_...json`.
Training prints stronger logs for every mini-batch, including `edge_logits`, `edge_probs`, per-edge gradients, average advantage, and the question indices used in that batch.
`num-iterations` now means the number of true training epochs. Each epoch traverses the full training split once and updates edges in mini-batches of size `batch-size`.

You can parameterize truthful and adversarial agents directly:

```bash
python GPTSwarm-mini/run_train.py --split dev --model-name qwen-max --num-truthful-solvers 3 --num-adversarial-solvers 1 --num-truthful-reviewers 2 --num-adversarial-reviewers 1 --num-iterations 20 --batch-size 4
```

If the full MMLU directory is not present, `run_train.py` and `run_eval.py` automatically fall back to the repository sample file `GPTSwarm/experiments/data/min_mmlu_logic.csv` when available.

## Run Evaluation

Use the saved artifact:

```bash
python GPTSwarm-mini/run_eval.py --split val --model-name qwen-max --threshold 0.5
```

Or pass edge probabilities explicitly:

```bash
python GPTSwarm-mini/run_eval.py --split test --model-name qwen-max --edge-probs 0.2,0.9,0.8
```

Run the random connected baseline:

```bash
python GPTSwarm-mini/run_eval.py --split val --mode random_connected --model-name qwen-max --num-truthful-solvers 3 --num-adversarial-solvers 1 --num-truthful-reviewers 2 --num-adversarial-reviewers 1 --random-edge-prob 0.5 --random-trials 5
```

## Data Format

Each MMLU CSV row must contain:

```text
question,A,B,C,D,correct_answer
```

The input prompt is formatted as:

```text
<question>
Option A: ...
Option B: ...
Option C: ...
Option D: ...
```

## Notes

- `temperature` is intentionally omitted to keep the implementation minimal.
- The final learned graph is produced by thresholding edge probabilities.
- The default output letter extractor returns the first valid `A/B/C/D` found in the model response.
