# Review-to-Product Retrieval

DATA304 Final Project · Hyesung Shin · 2024320020

Given five reviews of one product, the task is to return ten distinct product IDs from a catalog of 50,000. A query counts as a hit if its correct product appears anywhere in the ten.

| Submission | Details |
| --- | --- |
| Kaggle public Recall@10 | **0.77520** |
| Run from the repository root | `bash run_all.sh quick` |
| Output | `outputs/final/2024320020_final.csv` |
| Trained checkpoints | [models_2024320020.zip on Google Drive (1.3 GB)](https://drive.google.com/file/d/1BM16spl36PTRRuj8Tl8XxWP2iO6fwucc/view?usp=sharing) |
| Base model | `google-bert/bert-base-uncased` at revision `86b5e09` |

I started with SQLite BM25, which scored 0.38120. Combining a field-weighted BM25 retriever with a fine-tuned BERT bi-encoder raised public Recall@10 to 0.72333. The largest improvement after retrieval came from scoring each shortlisted product together with the reviews. The last experiment doubled the shortlist from 50 to 100 and improved the score by 0.00091.

[How to run](#how-to-run) · [Method](#method) · [Results](#results) · [Other experiments](#other-experiments) · [Rules followed](#rules-followed) · [Model selection](#model-selection) · [Repository layout](#repository-layout)

## How to run

After installing the dependencies and copying the course files, **`bash run_all.sh` runs the entire inference pipeline**. It defaults to `quick`. The separate stage scripts are for individual experiments.

Use Linux, Bash and an NVIDIA GPU with CUDA. I used the `conda_pytorch` environment on a SageMaker `ml.g6.2xlarge` instance (L4, 24 GB, Python 3.10.20). For quick mode, allow about 5 GB of workspace in addition to the Python environment. Based on individual stage timings, I estimate 4.5 hours on one L4, excluding downloads.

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

**Notebook alternative.** Select the `conda_pytorch` kernel and open a notebook in the cloned repository root. After copying the data, run this cell. It uses the kernel's interpreter, prints the progress in the cell, saves it to `outputs/quick_run.log` (overwritten on each run) and reports a failed run as a cell error.

```python
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True)
os.makedirs("outputs", exist_ok=True)
env = {**os.environ, "PYTHON_BIN": sys.executable, "PYTHONUNBUFFERED": "1"}
with open("outputs/quick_run.log", "w", buffering=1) as log, subprocess.Popen(
        ["bash", "run_all.sh", "quick"], env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as run:
    for line in run.stdout:  # show progress in the cell and keep a log
        print(line, end="", flush=True)
        log.write(line)
if run.returncode:
    raise RuntimeError(f"run_all.sh failed (exit code {run.returncode}). See outputs/quick_run.log")
```

The runner performs these steps in order.

1. Check the GPU and package versions, audit the course files and run the unit tests.
2. On first use, download the checkpoint ZIP and verify the archive and its 16 files against the [model manifest](artifacts/model_manifest.json). Reruns reuse the extracted checkpoints.
3. Encode the catalog and test reviews, then retrieve and score the first 50 products per query.
4. Extend each list to 100 and score the additional 50 products with both cross-encoders.
5. Combine the scores, apply the hub penalty, write the CSV and compare it with the submission.

If Drive blocks automatic downloads, place `models_2024320020.zip` beside `run_all.sh` and rerun the command. To select a different interpreter, use `PYTHON_BIN=python3 bash run_all.sh quick`. To resume a run, keep the same input files and checkpoints.

### 3. Check the result

The output is **`outputs/final/2024320020_final.csv`**. The runner checks the header, all 19,858 query IDs in test order and ten distinct valid catalog IDs per row. To repeat the format check independently, run

```bash
python scripts/validate_submission.py outputs/final/2024320020_final.csv
```

The [submission record](artifacts/experiments/final_deep.json) lists the CSV SHA-256 `b30d6dd3841e31c1a2caa68107902eb1f2fdd42649cb3abbae3f85492ff2b389`. Inspect `outputs/final/metrics.json` for the comparison.

- **Exact match** means `matches_submitted_file` is true.
- **Different hash** triggers a comparison of the ten ordered IDs for each query. Quick mode fails below 99.5% matching rows. This project-specific tolerance measures reproducibility across GPUs. Only the original submission has the reported leaderboard score.

The first 50 candidates were scored on a SageMaker L4 and the next 50 on a Colab T4. Combining the saved scores reproduces the exact hash. The original 50-candidate run was also checked from a clean copy on the L4. The complete 100-candidate run on a single L4 remains unverified.

### 4. Optional retraining

```bash
bash run_all.sh full
```

Use a separate fresh clone with the same data and packages. Full mode mines negatives, trains the development and full-data checkpoints, evaluates the hybrid retriever, rebuilds the proxy and hub counts, and scores 100 candidates. It requires access to the base BERT checkpoint. The runner refuses to reuse a quick-mode directory for training. Retraining can change the ranking across GPU environments. [Full reproduction guide](docs/reproduction.md)

## Method

```text
Five reviews + 50,000 catalog entries
    ├── BM25F over metadata + labelled-review expansion
    └── Fine-tuned BERT bi-encoder, mean of five similarities
                         ↓
         Hybrid ranking → 100 candidates
    ├── Cross-encoder A trained on BM25 negatives
    └── Cross-encoder B trained on hybrid negatives
                         ↓
         Fuse retrieval and reranking scores
         Subtract the hub penalty → 10 product IDs
```

### Candidate retrieval

**Lexical retrieval.** The baseline used SQLite FTS5. Reviews contain many common opinion words, so I estimated how often each review term also appeared in the correct product's metadata. BM25 v2 uses these supervised term weights, folds common plurals and weights title, store, features and description by 5, 1, 1 and 0.5. A second BM25 index groups labelled reviews by product. It adds a bonus only for unusually strong review matches. [BM25 baseline](docs/bm25_baseline.md) · [BM25 v2](docs/bm25_v2.md)

**Dense retrieval.** I encoded each review separately with BERT and averaged the five cosine similarities to each product. On validation, taking only the highest similarity scored 0.3648, compared with 0.4568 for the mean. Training used a listwise softmax loss with in-batch products and three BM25 hard negatives per query. The hybrid score adds three times the catalog-standardised dense score to the lexical score. [Dense retrieval](docs/dense_retrieval.md) · [Learning to rank](docs/ltr_finetuning.md)

### Reranking and final score

Both cross-encoders read the five reviews and one product passage in a single 512-token input, with up to 64 tokens per review. Each training group contains the correct product and seven alternatives. A draws alternatives from BM25. B draws them from the hybrid ranking. [Reranking](docs/reranking.md) · [Hard negatives](docs/hard_negatives.md)

```text
ensemble = (z(A) + z(B)) / 2
final    = 0.5 × z(hybrid) + 0.5 × z(ensemble) − 0.3 × log(1 + count / 2)
```

Here each `z` uses the mean and standard deviation of the original 50 candidates for that query and applies them to all 100. This keeps the relative order of the original candidates fixed when the extra 50 enter the list.

Some products repeatedly appeared in the top ten for unrelated queries. I counted these false matches on 8,000 labelled proxy queries, excluding each query's own correct product from its count. Dividing by two expresses the count per 4,000 queries, the scale used when choosing the penalty weight. [Hub penalty](docs/hub_penalty.md)

## Results

Both columns report Recall@10. Validation uses 4,000 held-out queries with five reviews each. A dash means I did not record a five-review validation score for that configuration. I evaluated the 50-candidate ensemble on a separate three-review proxy and measured candidate coverage locally for the 100-candidate run.

| Method | Validation | Kaggle public |
| --- | ---: | ---: |
| SQLite FTS5 BM25 | 0.3625 | 0.38120 |
| BM25 v2, metadata only | 0.5783 | 0.57538 |
| BM25 v2 + labelled-review expansion | 0.5585 | 0.60761 |
| Zero-shot BERT | 0.0170 | 0.02306 |
| BERT fine-tuned with listwise learning to rank | 0.4568 | 0.56058 |
| Hybrid retrieval | 0.6673 | 0.72333 |
| Hybrid + cross-encoder A | 0.7073 | 0.76916 |
| Hybrid + cross-encoder B | 0.7145 | 0.75929 |
| Hybrid + average of A and B | — | 0.77188 |
| Average of A and B + hub penalty, 50 candidates | — | 0.77429 |
| **Average of A and B + hub penalty, 100 candidates** | **—** | **0.77520** |

### Why validation and Kaggle disagreed

Each labelled product appears in just one training query. When I held out that query, the correct product had no reviews in the index, but competing products could still earn a review bonus. [BM25 validation Recall@10](artifacts/experiments/bm25_v2.json) fell from 0.5783 to 0.5585 with expansion, while public Recall@10 rose from 0.57538 to 0.60761.

For the hybrid and reranker rows, the validation runs used metadata-only BM25 and the Kaggle runs included review expansion. Among confident BM25 test predictions, 45–48% of the top-ranked IDs appeared in training. The actual overlap of the correct products is unknown.

I tested both conditions with a proxy split. Half the products contributed two reviews to the labelled index. Every query used three reviews, keeping query length comparable across the groups. The proxy reversed the order of A and B seen on ordinary validation, in line with Kaggle. The proxy still had limits. It favoured adding a third cross-encoder, but public Recall@10 fell from 0.77188 to 0.77127. [Proxy design and results](docs/memory_proxy.md)

| Reranker at depth 50 | Proxy validation Recall@10 |
| --- | ---: |
| A | 0.5995 |
| B at its submitted weight of 0.6 | 0.5955 |
| Average of A and B | 0.60425 |
| Average of A and B + hub penalty | 0.61325 |

### Why 100 candidates?

I retrained a development bi-encoder and compared three ways to build the shortlist. These numbers measure how often the answer reached the reranker. The development cross-encoders were unavailable for scoring the extra candidates locally.

| Shortlist | Tuning coverage | Validation coverage | Tuning misses recovered |
| --- | ---: | ---: | ---: |
| Hybrid top 50 | 87.38% | 87.88% | — |
| Hybrid top 50 + alternating BM25 and dense results | 91.80% | 92.20% | 177 of 505 |
| **Hybrid top 100** | **93.48%** | **93.48%** | **244 of 505** |

The 6.1 percentage point gain in tuning coverage exceeded the four-point threshold set before the experiment. In the test submission, added candidates entered the top ten for 2,260 of 19,858 queries. Doubling the number of scored pairs yielded a small public gain, from 0.77429 to 0.77520. [Candidate depth experiment](docs/candidate_depth.md)

## Other experiments

| Experiment | Outcome and decision |
| --- | --- |
| [BM25 field and review-level fusion](docs/bm25_tuning.md) | The early variants fell below BM25 v2. |
| [Self-training](docs/pseudo_labeling.md) | I trained a separate model with 2,762 pseudo-labelled test queries. It scored 0.76936, only 0.00020 above A. I excluded that checkpoint and its predictions from the final pipeline. |
| [Category classifier](docs/category_auxiliary.md) | Top-five category accuracy reached 79.5%, but tuning selected a ranking weight of zero. |
| [Approximate dense search](docs/ann_ivf.md) | With `nprobe = 8`, IVF search was six times faster than exact search. Dense validation Recall@10 fell from 0.4568 to 0.4400, so I kept exact search. |
| [Dense labelled-review bonus](docs/memory_proxy.md) | Public scores were 0.76865 with A and 0.76795 with A and B. Both fell below their respective baselines. |
| [Augmented cross-encoder C](docs/augmented_cross_encoder.md) | C scored 0.76906. Averaging A, B and C scored 0.77127, below 0.77188 for A and B. |
| [Learned fusion](docs/learned_fusion.md) | Five-fold cross-validation on the proxy tuning split favoured the simple average, 0.6040 versus 0.6028. |
| [Second-round bi-encoder](docs/ance_round2.md) | Replacing BM25 training negatives with hybrid negatives scored 0.76815 with the same 50-candidate rerankers and penalty, down from 0.77429. |

## Rules followed

- **Data.** The retrieval and ranking pipeline uses only the course-provided data and the approved pretrained BERT checkpoint. No external datasets, web crawling or external LLM APIs were used, and no review text was sent to an external service.
- **Model.** All three final checkpoints share the same base model, `google-bert/bert-base-uncased`. [`model_policy.py`](src/review_retrieval/model_policy.py) checks the pinned revision and the training provenance of local checkpoints. [Model eligibility](docs/model_eligibility.md)
- **Test data.** The three submitted models were fine-tuned on `train_gold.json`; test reviews are their inputs at prediction time. The test predictions motivated the [review expansion experiment](docs/bm25_v2.md); I fixed its parameters on the tuning split and chose between the two submitted variants using public Recall@10. Apart from this choice and the final selection below, every setting was chosen on training queries. The guidelines allow training on the reviews in `test_queries.json`, so I also tried self-training with 2,762 pseudo-labelled test queries; it gained only 0.00020 in public Recall@10, and the final ensemble uses the supervised checkpoints.
- **Reproducibility.** I used seed 42 for the data split and model training. Quick mode checks the downloaded models and compares the output with the submitted file as described [above](#3-check-the-result).
- **Repository contents.** The four course data files, model weights and generated outputs are excluded by [`.gitignore`](.gitignore).

## Model selection

- **Development.** I trained the development models on 12,000 queries, tuned the stopping epochs and dense weight on 4,000, and held out 4,000 for validation. The [BM25 validation index](artifacts/experiments/bm25_v2.json) used all 16,000 non-validation queries for term statistics and review expansion. I then retrained the final checkpoints on all 20,000 labelled queries.
- **Fusion.** The proxy tuning split determined the ensemble weight and hub penalty. To score one proxy split, I counted false matches on the other. For test inference the counts use both splits.
- **Submission.** I selected the highest public Recall@10 among the fixed submissions. The [selection record](docs/final_selection.md) lists the alternatives, and the [evaluation notes](docs/evaluation_metrics.md) include additional ranking metrics.

## Repository layout

| Path | Contents |
| --- | --- |
| [run_all.sh](run_all.sh) | Main entry point for inference and retraining |
| [scripts/](scripts/) and [src/review_retrieval/](src/review_retrieval/) | Training, retrieval, scoring, fusion and submission checks |
| [tests/](tests/) | Unit tests, also runnable with `python -m unittest discover -s tests` |
| [artifacts/](artifacts/) | Data audit, split IDs, checkpoint hashes, selected settings and submission fingerprints |
| [docs/](docs/) | Experiment records and reproduction details |
| [notebooks/](notebooks/) | SageMaker and Colab runs |
| [report/](report/) | Upload [main.tex](report/main.tex) and [references.bib](report/references.bib) to one Overleaf project and compile with pdfLaTeX and BibTeX. |
