# TRLRec

TRLRec is a two-tier reinforcement learning framework for user-centric,
knowledge-aware recommendation. It combines dynamic user-interest graph
refinement with user-aware diffusion-based hard negative sampling.

## Repository Contents

- `train.py`: main training and evaluation entry point.
- `models/`: recommendation model, diffusion modules, and the two RL agents.
- `config/`: dataset-specific configurations.
- `data/`: processed interaction, knowledge graph, and user-interest files.
- `prepare_llm_input.py`: builds provider-compatible LLM prompts from the
  training histories when reproducing user-interest generation.
- `evaluate.py`: Recall, NDCG, Precision, and Hit Ratio evaluation.

## Environment

The implementation was tested with Python 3.8 and PyTorch. Install the
PyTorch Geometric packages according to the installed PyTorch and CUDA
versions, then install the remaining dependencies:

```bash
pip install numpy pandas scipy scikit-learn gensim hdbscan \
    nltk tqdm prettytable requests tenacity
```

## Data Preparation

The repository includes the processed datasets and the precomputed
user-interest graphs used by the model. The repository does not include LLM
input/output files or provider credentials. To reproduce the interest-
generation stage, regenerate the provider-compatible input file directly
from the training data:

```bash
python prepare_llm_input.py --dataset book-crossing
```

Upload the generated JSONL file to the batch interface of your chosen LLM
provider. Save the returned file as:

```text
batch_output/{dataset}_max30_output.jsonl
```

The training pipeline reads this file when the dynamic interest-graph RL
stage is enabled. The generated input and output directories are ignored by
Git because they are experiment artifacts. If the LLM output is absent,
training falls back to the provided precomputed interest graph and disables
the dynamic interest-graph reconstruction stage. Do not commit API keys or
provider credentials.

## Training

```bash
python train.py --dataset book-crossing --gpu_id 0
python train.py --dataset dbbook2014 --gpu_id 0
python train.py --dataset ml1m --gpu_id 0
```

Checkpoints and metric outputs are written to the directory specified by
`--checkpoint_dir` and `--metrics_out`.

## License and Citation

Please add the project license and the paper citation before public release.
