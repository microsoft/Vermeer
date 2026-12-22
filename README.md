# Vermeer

Autoregressive generative modeling of microscopy predicts protein localization.

Vermeer extends autoregressive generative modeling of natural images to multi-channel microscopy images. We train Vermeer on the Human Protein Atlas, using protein language model features of protein sequence as conditioning information.

Given the first three reference channels and a protein's ESM-C embedding, the model generates the corresponding fluorescent protein channel. `tutorial.ipynb` demonstrates this virtual staining task. To run this notebook, first download example the model checkpoints below (specifically the tokenizer and vermeer-L-AP). The provided yaml file `vermeer.yaml` can be used to create a conda/mamba environment to run this notebook. `tutorial.ipynb` outputs a generated virtual stain and attention profile using the data in `example_data/`. Estimated run time with a GPU is 2 minutes (tested on an A100-40GB)

![Unseen protein generation with attention](assets/unseen_protein_generation_w_attention.gif)

## Model Weights

Vermeer model checkpoints can be downloaded from HuggingFace:

| Model | Params | Checkpoint |
| --- | --- | --- |
| `vermeer_B` | 112M | [microsoft/vermeer-B](https://huggingface.co/microsoft/vermeer-B/tree/main) |
| `vermeer_L` | 344M | [microsoft/vermeer-L](https://huggingface.co/microsoft/vermeer-L/tree/main) |
| `vermeer_L_CA` | 344M | [microsoft/vermeer-L-CA](https://huggingface.co/microsoft/vermeer-L-CA/tree/main) |
| `vermeer_L_AP` | 344M | [microsoft/vermeer-L-AP](https://huggingface.co/microsoft/vermeer-L-AP/tree/main) |
| `vermeer_L_esm6B_multiscale` | 345M | [microsoft/vermeer-L-esm6B-multiscale](https://huggingface.co/microsoft/vermeer-L-esm6B-multiscale/tree/main) |
| `vermeer_XL` | 777M | [microsoft/vermeer-XL](https://huggingface.co/microsoft/vermeer-XL/tree/main) |

`vermeer_L_esm6B_multiscale` is conditioned on ESM-C 6B embeddings and is trained on images at multiple scales, including single-cell crops. All other checkpoints use ESM-C 600M and are trained on full fields-of-view. Model details can be found in the corresponding vermeer_config.json file for each checkpoint on HuggingFace. 

The pretrained tokenizer can be downloaded from the LlamaGen HuggingFace: [vq_ds16_c2i.pt](https://huggingface.co/FoundationVision/LlamaGen/resolve/main/vq_ds16_c2i.pt)

Scripts for preparing the dataset load ESM-C 600M through the `esm` package and ESM-C 6B through HuggingFace `transformers` (`biohub/ESMC-6B`). Weights are automatically downloaded if they are not already cached. The weights can also be downloaded manually from Biohub HuggingFace: [ESMC-600M](https://huggingface.co/biohub/ESMC-600M/tree/main), [ESMC-6B](https://huggingface.co/biohub/ESMC-6B/tree/main)

## Installation

First clone the repository:

```bash
git clone https://github.com/microsoft/Vermeer.git
cd Vermeer
```

Then create and activate a conda/mamba environment using the provided `vermeer.yaml` file:

```bash
mamba env create -f vermeer.yaml
mamba activate vermeer
```

Finally, from the repository root, install Vermeer as an editable package (estimated install time is \< 5 minutes):

```bash
pip install -e .
```

### Tested environment

`vermeer.yaml` lists the full dependencies; software was tested on the following environment

| Component | Version |
| --- | --- |
| OS | Rocky Linux 8.10 (x86_64) |
| Python | 3.12 |
| PyTorch | 2.10.0 |
| CUDA | 12.8 |
| cuDNN | 9.10.2 |

Other key packages: numpy 2.5.1, `esm` 3.2.3, `transformers` 4.48.1, `accelerate` 1.14.0, `mcp` 2.1.0, `torchmetrics` 1.9.0, `torch-fidelity` 0.3.0, `scikit-image` 0.26.0.

A GPU driver that supports CUDA 12.8 or newer is required to run on GPU.

## Training/Fine-tuning Vermeer

To train a new model, first download the raw microscopy images from the Human Protein Atlas using the scripts `scripts/prepare_data/download_images_parallel.py` and `scripts/prepare_data/hpa_stratified_preprocessing_final.py`:

```bash
cd scripts/prepare_data
python download_images_parallel.py --output-dir <output_dir>
# specify the paths in the config file at the beginning of this script
python hpa_stratified_preprocessing_final.py --image_size 256
```

Then compute the ESM-C embeddings:

```bash
# From the repository root
# Update paths to those set in the config file in scripts/prepare_data/hpa_stratified_preprocessing_final.py
python vermeer/dataset/prepare_protein_prefix.py \
    --input_dir <input_dir> \
    --h5_filename protein_prefix.h5 \
    --metadata_dir <output_metadata_dir> \
    --device cuda
```
and tokenize all of the images:

```bash
# Update paths to those set in the config file in scripts/prepare_data/hpa_stratified_preprocessing_final.py and for vq-ckpt if necessary.
python vermeer/autoregressive/train/extract_codes_ca.py \
    --data-path <input_data_path> \
    --code-path <output_code_path> \
    --vq-ckpt vq_ds16_c2i.pt \
    --ten-crop \
    --rotate \
    --debug \
    --label-type esm_embed_mean_pool \
    --label-file protein_prefix.h5 \
    --n-channels 4 \
    --num-workers 4 \
    --image-size 256
```

Before training, download the checkpoint needed for your workflow:

- **Re-training Vermeer:** download a pretrained LlamaGen checkpoint from [LlamaGen](https://github.com/foundationvision/llamagen), such as [`c2i_L_256.pt`](https://huggingface.co/FoundationVision/LlamaGen/resolve/main/c2i_L_256.pt) and pass it with `--pretrained-gpt_ckpt`
- **Fine-tuning Vermeer on new data:** download a Vermeer model checkpoint and pass it with `--gpt_ckpt`.

Then run the training script `vermeer/autoregressive/train/train_ca.py`:

```bash
# Update paths for results-dir (where model checkpoints are saved), code-path (input codes), and for --pretrained-gpt-ckpt / --gpt-ckpt if necessary. 
torchrun \
    --nnodes=1 --nproc_per_node=2 --node_rank=0 \
    --master_port=12334 \
    vermeer/autoregressive/train/train_ca.py \
    --results-dir <output_dir> \
    --val-dirs val1,val2,cell_line_holdouts \
    --code-path <code_path> \
    --image-size 256 \
    --gpt-model GPT-L \
    --num-workers 8 \
    --ckpt-every 5000 \
    --lr 1e-4 \
    --epochs 150 \
    --experiment-name "hpa_split_size_256" \
    --global-batch-size 96 \
    --val-every 1000 \
    --gpt-type ca_esm_embed_mean_pool \
    --pretrained-gpt-ckpt c2i_L_256.pt \
    --lr-schedule lin \
    --warmup-epochs 10
```

Evaluation can be run using the evaluation script, `scripts/eval/run_eval_pipeline.sh` and adjusting the necessary path names to point to the correct locations of data and model checkpoints. This wrapper calls several scripts that compute different evaluation  metrics (FID, mean-squared error, etc.). For a more detailed description of the various evaluation metrics, please refer to the preprint. 

## Acknowledgements

Built on [LlamaGen](https://github.com/FoundationVision/LlamaGen). Protein representations from [ESM-C](https://github.com/Biohub/esm). Microscopy data from the [Human Protein Atlas](https://www.proteinatlas.org/).
