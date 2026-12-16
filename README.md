# Matching five reviews to a catalog product

DATA304 · Hyesung Shin · 2024320020

The system ranks 50,000 products for each set of five reviews and returns ten distinct product IDs. The submitted file scored **0.77520 Recall@10 on the public Kaggle leaderboard**.

## Reproduce the submission

Use a Linux terminal with Bash and a CUDA-enabled NVIDIA GPU. The course SageMaker setup was `ml.g6.2xlarge` (L4, 24 GB) with the `conda_pytorch` environment and Python 3.10.20. Allow roughly 4.5 hours on one L4 for inference, plus download time. This is an estimate from the individual stages.

### 1. Clone and add the course files

```bash
git clone https://github.com/nuvohs1/20262R0136DATA30400.git
cd 20262R0136DATA30400
```

Copy the four original course files into the existing directory so these paths resolve from the repository root.

```text
project_release/
    catalog.json
    train_gold.json
    test_queries.json
    category_taxonomy.txt
```

### 2. Install and run

On SageMaker, activate `conda_pytorch` in the terminal first. The reference environment used PyTorch 2.10.0+cu128, NumPy 2.2.6 and Transformers 5.20.2. The command below keeps an existing matching CUDA build of PyTorch.

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__); assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))"
bash run_all.sh quick
```

**Notebook alternative.** Select the `conda_pytorch` kernel and open a notebook in the cloned repository root. After copying the data, run this cell. It uses the kernel's interpreter and reports a failed command as a cell error.

```python
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True)
subprocess.run(["bash", "run_all.sh", "quick"], check=True,
               env={**os.environ, "PYTHON_BIN": sys.executable})
```

The runner checks the environment, audits the data and runs the tests. It downloads [models_2024320020.zip (1.3 GB)](https://drive.google.com/file/d/1BM16spl36PTRRuj8Tl8XxWP2iO6fwucc/view?usp=sharing) and verifies the archive and all 16 files against the [model manifest](artifacts/model_manifest.json). If Drive blocks automatic downloads, place the intact ZIP beside `run_all.sh` and rerun the command. Keep the same data and checkpoints when resuming an interrupted run.

### 3. Check the result

The output is **`outputs/final/2024320020_final.csv`**. The runner checks the header, all 19,858 query IDs in test order and ten distinct valid catalog IDs per row. To repeat the format check independently, run

```bash
python scripts/validate_submission.py outputs/final/2024320020_final.csv
```

The [submission record](artifacts/experiments/final_deep.json) lists the CSV SHA-256 `b30d6dd3841e31c1a2caa68107902eb1f2fdd42649cb3abbae3f85492ff2b389`. Inspect `outputs/final/metrics.json` for the comparison.

- **Exact match** means `matches_submitted_file` is true.
- **Different hash** triggers a comparison of the ten ordered IDs for each query. Quick mode fails below 99.5% matching rows. This project-specific tolerance measures reproducibility across GPUs. Only the original submission has the reported leaderboard score.

The first 50 candidates were scored on a SageMaker L4 and the next 50 on a Colab T4. Combining the saved scores reproduces the exact hash. The original 50-candidate run was also checked from a clean copy on the L4. The complete 100-candidate run on a single L4 remains unverified.

For retraining, use a separate fresh clone with the same course files and packages, then run `bash run_all.sh full`. This mode downloads the pinned base BERT checkpoint, trains development and full-data models, and rebuilds the ranking. Allow additional GPU time and storage. See [reproduction details](docs/reproduction.md).

## How the ranking works

1. **Retrieve 100 products.** BM25F weights the title, store, features and description separately. An additional index rewards strong matches to labelled reviews. A shared BERT encoder scores each product against each of the five reviews. We add three times the catalog-standardised mean cosine similarity to the lexical score.
2. **Rerank the shortlist.** Two BERT cross-encoders read the reviews and one product together. One trained on BM25 negatives, the other on hybrid negatives. We average their standardised scores and mix that average with the retrieval score at equal weights. All fusion statistics come from the original first 50 candidates and apply to all 100.
3. **Penalise frequent false matches.** For each product, we count incorrect top-ten appearances across 8,000 labelled proxy queries. We subtract `0.3 × log(1 + count / 2)` and return the top ten. [Hub penalty](docs/hub_penalty.md)

## Results

| Method | Public Recall@10 |
| --- | ---: |
| SQLite FTS5 BM25 | 0.38120 |
| BM25F with learned term weights and plural folding | 0.57538 |
| BM25F with labelled-review expansion | 0.60761 |
| Zero-shot BERT | 0.02306 |
| BERT fine-tuned with listwise learning to rank | 0.56058 |
| Hybrid retrieval | 0.72333 |
| Hybrid + BM25-negative reranker | 0.76916 |
| Hybrid + both rerankers | 0.77188 |
| Both rerankers + hub penalty, 50 candidates | 0.77429 |
| **Both rerankers + hub penalty, 100 candidates** | **0.77520** |

Extending the hybrid ranking recovered 244 of 505 missed products on 4,000 tuning queries. Alternating between separate BM25 and dense lists recovered 177. The extra candidates changed 2,260 test lists, with a public gain of 0.00091. [Depth comparison](docs/candidate_depth.md)

The final models fine-tune [bert-base-uncased at revision 86b5e09](docs/model_eligibility.md) on the supplied labelled queries. Development used 12,000 queries for fitting, 4,000 for tuning and 4,000 for validation. Final training used all 20,000. We examined predicted IDs to assess possible train/test product overlap. The true overlap is unknown. A separate [self-training experiment](docs/pseudo_labeling.md) used unlabelled test reviews and scored 0.76936. We chose the highest public score among the submitted variants. [Selection record](docs/final_selection.md)

The [Overleaf source](report/main.tex) and [bibliography](report/references.bib) contain the current report. Upload both files to one project and compile `main.tex` with pdfLaTeX and BibTeX. The older PDF in the repository predates the 100-candidate run.
