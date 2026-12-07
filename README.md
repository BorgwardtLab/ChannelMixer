# ChannelMixer: A Pretrainable Tokenizer for Scalable Multi-Channel Vision Transformers

[**Paper NeurIPS26**](https://openreview.net/pdf?id=Wrq9Wj3xln) | [**Checkpoints**](https://doi.org/10.5281/zenodo.24886172) | [**License**](LICENSE)

[Install](#installation) · [Quick start](#quick-start) · [Data](#data) · [Models](#pretrained-models) · [Evaluate](#evaluate-checkpoints) · [Reproduce](#reproducing-the-paper) · [Citation](#citation)



**TL;DR**: ChannelMixer mixes all channels of an image patch into a single token, so the ViT sequence length no longer grows with the number of channels. Pretrained as a channel-agnostic autoencoder, it serves as the tokenizer for supervised or self-supervised ViTs.

<p align="center">
  <img src="assets/figures/channel_mixer_overview.png" width="90%" alt="ChannelMixer overview">
</p>

On multi-channel imaging benchmarks with 3 to 29 channels, ChannelMixer matches or outperforms channel-adaptive state-of-the-art methods. On 29-channel images with a ViT-S/16, it uses about 20× fewer FLOPs and 29× fewer tokens than rolled-out tokenizers.

The repository includes tokenizer pretraining, supervised and DINOv2 training, data loaders for CHAMMI/PBMC/BSCCM/So2Sat, and scripts for reproducing Tables 2c, 3, 4 and 5.

## Installation

Tested with Python 3.11 and PyTorch 2.6 (CUDA 12.4) on Linux. Install [Poetry](https://python-poetry.org/docs/#installation), then:

```bash
git clone https://github.com/BorgwardtLab/ChannelMixer.git && cd ChannelMixer
mamba create --name channel_mixer python=3.11 && mamba activate channel_mixer
poetry config virtualenvs.create false --local
poetry install
```

### Quick start

Check the installation on CPU with synthetic inputs—no data, checkpoints or SLURM required:

```bash
python -m channel_mixer.repro.smoke
```

This checks configuration loading and tokenizer forward/backward passes for 3- and 5-channel images. Success prints `Installation smoke check passed (config, forward, backward).`

### Configure paths

Before training, evaluation or running notebooks, create a local paths config:

```bash
cp channel_mixer/conf/paths/example.yaml channel_mixer/conf/paths/mycluster.yaml
# Edit mycluster.yaml to set your data, checkpoint and output paths.
export REPRO_PATHS=mycluster
```

Set `base_data_path` to your data directory, `checkpoints_path` to the extracted checkpoint directory, and `repro_root` to a separate directory for reproduction outputs. Local paths configs are excluded from Git.

## Data

Download only the datasets you need. Replace `/path/to/data` with your configured `base_data_path`:

```bash
reproduce/download_data.sh chammi --root /path/to/data   # Zenodo 7988357, CC BY 4.0
reproduce/download_data.sh pbmc   --root /path/to/data   # ETH Research Collection, CC BY-SA 4.0
reproduce/download_data.sh so2sat --root /path/to/data   # mediaTUM 1483140, CC BY 4.0
```

The script verifies downloads and creates:

```text
<base_data_path>/
├── CHAMMI/{Allen,HPA,CP}/
├── CHAMMI_shards/                        # tar shards of CHAMMI for node-local staging (see below)
├── PBMC/{Training,Test}/
├── So2Sat/{training,validation,testing}.h5
└── downloads/                            # downloaded CHAMMI and PBMC archives
```

**BSCCM (CC0):** Use the full `BSCCM` dataset (about 211 GB compressed), not the `-tiny` or `-coherent` versions. Dryad serves it only with an API token (datadryad.org account, API section). With the token, `pip install bsccm` and run `DRYAD_TOKEN=<token> reproduce/download_data.sh bsccm --root <base_data_path>`; the download needs about three times the compressed size of free space at peak. Alternatively download it from the [BSCCM homepage](https://waller-lab.github.io/BSCCM/) and extract it into `<base_data_path>/BSCCM/`. The directory must contain `BSCCM_global_metadata.json`, `BSCCM_index.csv`, `BSCCM_surface_markers.csv` and `BSCCM_images.zarr`. Keep this directory writable for the `processed/` cache. The paper's splits, label maps and normalization factors are included in [repro/reference/bsccm/](channel_mixer/repro/reference/bsccm/).

## Pretrained models

Model checkpoints are not included in the Git repository. They are in [the checkpoint release on Zenodo](https://doi.org/10.5281/zenodo.24886172) as four archives (table below). Download one archive, or all four via the script:

```bash
reproduce/download_checkpoints.sh tokenizers   # or supervised, notebooks, dino
reproduce/download_checkpoints.sh all
```

The script checks each archive's checksum, unpacks it into `channelmixer_checkpoints/` in the repository root and deletes the archive. The default `checkpoints_path` points to this folder. To store the checkpoints elsewhere, pass `--root <dir>` and set `checkpoints_path` to `<dir>/channelmixer_checkpoints` in your paths config. If you download the archives by hand, unzip them in the same place.

| Archive | Size | Contents and use |
|---|---|---|
| `channelmixer_tokenizers.zip` | 0.9 GB | Pretrained tokenizers for CM-ViT training: `tokenizer_cells/` and `tokenizer_so2sat/`; and the cells tokenizers of the Table 2b depth ablation (`tokenizer_cells_<eXdY>/`) |
| `channelmixer_supervised.zip` | 23.5 GB | 75 models for evaluating Tables 4, 5 and 2c without training |
| `channelmixer_notebooks.zip` | 4.0 GB | Models for the interpretability, missing-channel and reconstruction notebooks, with `tokenizer_cells/` |
| `channelmixer_dino.zip` | 1.6 GB | Table 3: the Standard and ChannelMixer DINOv2 models (`dino/bsccm_<method>/`) |

`tokenizer_cells/` and `tokenizer_so2sat/` have encoder depth 3 and decoder depth 1 (e3d1) and are the tokenizers of all CM-ViT results in Tables 2c, 4 and 5. The cells tokenizer was pretrained on CHAMMI, PBMC and unlabeled BSCCM cells, excluding BSCCM's labeled cells; the So2Sat tokenizer was pretrained on So2Sat. The depth-ablation tokenizers `tokenizer_cells_{e1d1,e2d2,e3d3,e6d3,e6d6}/` were pretrained on the same cells (e6d3 with learning rate 1.25·10⁻³, e6d6 with 6.25·10⁻⁴).



### Use a pretrained tokenizer in your own code

The tokenizer maps an image with any number of channels to one token per patch:

```python
import torch
from omegaconf import OmegaConf

from channel_mixer.models.vision_transformer import ChannelMixingTokenizer

run = "channelmixer_checkpoints/tokenizer_cells"  # or tokenizer_so2sat
config = OmegaConf.load(f"{run}/config.yaml").model
state = torch.load(f"{run}/model.ckpt", map_location="cpu", weights_only=True)["state_dict"]
weights = {k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")}

tokenizer = ChannelMixingTokenizer(
    img_size=config.image_size,
    patch_size=config.patch_size,
    embed_dim=384,  # ViT-S width
    **OmegaConf.to_container(config.tokenizer_kwargs),
)
tokenizer.load_state_dict(weights)
tokenizer.eval()

images = torch.rand(2, 5, 224, 224)  # (batch, channels, height, width)
with torch.no_grad():
    tokens = tokenizer(images)  # (2, 196, 384): one token per 16×16 patch
```

Normalize inputs as in training: scale each channel of each image to [0, 1], then standardize it with per-channel dataset statistics. A channel that is all zeros is treated as padding and ignored. The tokens can be passed to any transformer. [SupervisedViT](channel_mixer/models/SupervisedViT.py) and [DINO](channel_mixer/models/DINO.py) show how this repository adds the class token and position embeddings.

## Evaluate checkpoints

After configuring paths and downloading the dataset and supervised checkpoint archive, evaluate a model locally:

```bash
# Arguments: <table> <method> <dataset> [seed]
reproduce/verify_eval.sh t4 cm pbmc 42 --local --dry-run
reproduce/verify_eval.sh t4 cm pbmc 42 --local
```

Omit `--local` to submit a single-GPU SLURM job. Local evaluation uses the active Python environment; one visible GPU is recommended (e.g. `CUDA_VISIBLE_DEVICES=0`).  Repeat for seeds 43 and 44, then compare with the paper:

```bash
python -m channel_mixer.repro.collect t4 --root /path/to/results_repro/_verify_eval
```

Replace `/path/to/results_repro` with your `repro_root`. Missing seeds are marked incomplete. 

The script configures data paths automatically, uses the supplied BSCCM splits and normalization factors, and runs feature extraction plus 1-NN evaluation for CHAMMI.

## Reproducing the paper

The scripts below submit SLURM jobs for seeds 42–44 and save outputs under `repro_root`. Supervised training logs to Weights & Biases: run `wandb login` first, or set `WANDB_MODE=offline` (or `disabled`). Reading CHAMMI's many small files or So2Sat's 52 GB file from a shared file system is slow; set `REPRO_STAGE_DIR` to a node-local directory (e.g. `/dev/shm`) and each job copies its dataset there first.

| Script | Arguments |
|---|---|
| `reproduce/table4.sh` | `<standard\|rolledout\|cm> <dataset>` |
| `reproduce/table5.sh` | `<standard\|rolledout\|cm>` — CHAMMI OOD evaluation of completed Table 4 runs |
| `reproduce/table2c.sh` | `<scratch\|frozen\|trainable> <dataset>` |
| `reproduce/pretrain.sh` | `e3d1 <cells\|so2sat>` — tokenizer pretraining; `--short` runs the first 3 epochs |
| `reproduce/dino.sh` | `<standard\|rolledout\|cm>` — Table 3: BSCCM DINOv2 training and held-out linear probing; `cm` starts from `tokenizer_cells_e3d3/` (tokenizers archive) |


Datasets: `chammi`, `pbmc`, `bsccm3`, `bsccm10`, `so2sat`. Cells pretraining needs CHAMMI, PBMC and the full BSCCM dataset.

Preview a run, check the training pipeline, then launch the full experiment:

```bash
reproduce/table4.sh cm pbmc --dry-run
reproduce/table4.sh cm pbmc --smoke
reproduce/table4.sh cm pbmc
```

`--smoke` limits training to 20 batches on one GPU but still evaluates full splits (around 30 minutes for So2Sat). After training and evaluation finish:

```bash
python -m channel_mixer.repro.collect t4    # t4 | t5 | t2c | pretrain | dino
```


### Training without SLURM

Run a training script directly. Lightning starts four DDP processes (one per GPU):

```bash
python channel_mixer/scripts/05_train_supervised.py experiment=repro/main \
    repro/method=cm repro/dataset=pbmc paths=mycluster training.seed=42 \
    paths.repro_run_dir=/path/to/output
```



## Code structure

| Directory | Contents |
|---|---|
| [channel_mixer/models/](channel_mixer/models/) | Tokenizers, autoencoder, supervised ViT and DINO |
| [channel_mixer/datasets/](channel_mixer/datasets/) | Data loaders, augmentations and channel padding |
| [channel_mixer/scripts/](channel_mixer/scripts/) | Training, feature extraction and evaluation entry points |
| [channel_mixer/conf/](channel_mixer/conf/) | Hydra configs; paper recipes in `experiment/repro/` |
| [channel_mixer/repro/](channel_mixer/repro/) | Experiment registry, result collection and reference values |
| [channel_mixer/notebooks/](channel_mixer/notebooks/) | Paper figure analyses; use `REPRO_PATHS` and run from this directory |
| [reproduce/](reproduce/) | Paper reproduction launchers and data downloads |
| [tests/](tests/) | Model, dataset and reproduction tests |

Run the tests on CPU with:

```bash
pytest
```

Tests that need the datasets are skipped. To run them, pass your paths config: `tests/run_tests.sh mycluster`.

## Citation

```bibtex
@inproceedings{miklautz2026channelmixer,
  title     = {ChannelMixer: A Pretrainable Tokenizer for Scalable Multi-Channel Vision Transformers},
  author    = {Miklautz, Lukas and Miranda, Lucas and Bulat, Nikola and Lambacher, Armin and Chen, Dexiong and Borgwardt, Karsten},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Acknowledgements

We thank the authors of [DINO](https://github.com/facebookresearch/dino),
[DINOv2](https://github.com/facebookresearch/dinov2),
[timm](https://github.com/huggingface/pytorch-image-models), and
[MorphEm](https://github.com/broadinstitute/MorphEm) for the implementations this
project builds on. We also acknowledge
[ChannelViT](https://github.com/insitro/ChannelViT),
[DiChaViT](https://github.com/chaudatascience/diverse_channel_vit), and
[ChA-MAEViT](https://github.com/chaudatascience/cha_mae_vit), whose architectures
we use in our efficiency comparisons and whose original codebases we use for
the comparative experiments reported in the paper.

## License

The ChannelMixer code and the model checkpoints are released under the [BSD 3-Clause license](LICENSE).
Adapted third-party code retains its upstream terms and
[notices](THIRD_PARTY_NOTICES.txt). Dataset licenses are listed in the Data section.
