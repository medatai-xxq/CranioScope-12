# CranioScope-12

[简体中文](README.md) | **English**

**Reference scores for twelve head CT findings · Inference-only release candidate · Non-commercial research use**

CranioScope-12 takes a three-dimensional head CT volume (`.nii` or `.nii.gz`) and
produces twelve structured reference scores for imaging research, inference result
reproduction, and inference prototype integration. The model aggregates multiscale
3D visual features into a whole-image representation and compares it with exported,
fixed positive and negative prompt vectors. Inference does not require a report,
segmentation mask, or text encoder.

## Features

- **One CT, twelve outputs:** a fixed finding order with multiple findings able to respond simultaneously.
- **Standalone inference:** no dependency on the historical training project; matching weights are downloaded from Hugging Face.
- **Defined preprocessing:** explicit HU loading, resampling, cropping, and padding rules; unsupported input geometry may be rejected with a recorded reason.
- **Traceable outputs:** raw scores, 0–1 reference scores, input quality checks, a weight checksum, and runtime information.

## Quick start

This GitHub repository contains inference code, model configuration, documentation,
and reference outputs. Weights and example CT volumes are hosted on
[Hugging Face: medatai/CranioScope-12](https://huggingface.co/medatai/CranioScope-12).
Download the required files and place them at the following paths without changing
their filenames:

| File | Download | Destination |
|---|---|---|
| Inference weights | [weights.pt](https://huggingface.co/medatai/CranioScope-12/resolve/main/weights/weights.pt?download=true) | `weights/weights.pt` |
| Matching configuration (already included here) | [model.json](https://huggingface.co/medatai/CranioScope-12/resolve/main/weights/model.json?download=true) | `weights/model.json` |
| Example CT 03 (optional) | [pat03_head_ct.nii.gz](https://huggingface.co/medatai/CranioScope-12/resolve/main/examples/data/pat03_head_ct.nii.gz?download=true) | `examples/data/pat03_head_ct.nii.gz` |
| Example CT 09 (optional) | [pat09_head_ct.nii.gz](https://huggingface.co/medatai/CranioScope-12/resolve/main/examples/data/pat09_head_ct.nii.gz?download=true) | `examples/data/pat09_head_ct.nii.gz` |

If you use your own CT, only the weights need to be downloaded; the model
configuration must match the weights. Create `examples/data/` if necessary when
downloading the optional examples in a browser. Private Hugging Face repositories
require login with an account that has read access.

If you already have a compatible environment, run directly from the repository
root without installing the project or recreating the environment. Use Python
3.10 and install the dependencies listed in [requirements.txt](requirements.txt)
in your own environment. Input requirements and operating instructions are provided
in the [inference guide (Chinese)](docs/INFERENCE.md). The code does not automatically
download models or install dependencies.

```bash
# Score a head CT confirmed to be non-contrast and expressed in HU.
python scripts/smoke_infer.py \
  --image /path/to/head_ct.nii.gz \
  --case-id example001 --input-space native --confirm-hu --device cuda:0
```

On success, the script prints `SINGLE_CT_INFERENCE_PASSED` and the output location.
Each run creates a new directory under `outputs/`:

| File | Contents |
|---|---|
| `scores.json` | Twelve raw and 0–1 reference scores, input quality checks, and runtime information |
| `scores.csv` | Twelve rows containing finding names and scores |
| `completion.json` | Functional check status, model checksum, and output paths |

For JSON output only, use the CLI directly:

```bash
mkdir -p outputs
python -m cranioscope12 infer --bundle weights \
  --image /path/to/head_ct.nii.gz --case-id example001 \
  --input-space native --confirm-hu --device cuda:0 \
  --output outputs/example001.json
```

Existing outputs are not overwritten by default. Use `--input-space native` for
original HU NIfTI volumes. Do not supply MRI, localizer images, screenshots,
windowed images, or contrast-enhanced series whose suitability has not been
confirmed. `--confirm-hu` records the operator's confirmation; it does not
automatically identify the imaging modality.

## Model overview

The model first learns image representations through CT–report contrastive
learning and an auxiliary brain-region segmentation task. It is then trained
with disease supervision using twelve weak labels derived from report rules and
text review. Disease training uses 33,421 training cases, with model selection on
4,046 development cases screened for patient overlap with training exposure.
Inference retains only the whole-image visual network and fixed prompt vectors;
no report or segmentation output is required.

The existing internal test cohort contains 4,024 cases, of which 4,012 were
successfully scored. The equally weighted twelve-task macro AUROC is 0.9281 and
macro average precision (AP) is 0.5838. Macro averages do not describe the performance
of every individual task, and these results should not be interpreted as external
clinical validation.

## Twelve outputs

| Finding | Output key |
|---|---|
| Intracranial hemorrhage | `intracranial_hemorrhage` |
| Cerebral infarction | `cerebral_infarction` |
| Lacunar infarction | `lacunar_infarction` |
| Ventricular enlargement or hydrocephalus | `ventricular_enlargement` |
| Midline shift | `midline_shift` |
| Intracranial space-occupying lesion | `mass` |
| Brain atrophy | `brain_atrophy` |
| White matter disease | `white_matter_disease` |
| Brain edema or swelling | `brain_edema_swelling` |
| Subdural or epidural effusion | `extraaxial_effusion` |
| Cranial postoperative status | `cranial_postoperative` |
| Encephalomalacia | `encephalomalacia` |

Postoperative status describes an imaging state rather than a disease diagnosis.
The twelve scores do not need to sum to one.

## Model files and public examples

- `weights/weights.pt`: compact whole-image inference weights downloaded from Hugging Face; excluded from this GitHub repository.
- `weights/model.json`: finding order, preprocessing contract, weight checksum, and source checkpoint identifiers.
- The two example CTs originate from [UCLH Stroke EIT Radiology Data](https://zenodo.org/records/1215676) and are available on Hugging Face for inference demonstrations. The images are independently licensed under CC BY 4.0. Attribution, sources, license information, report summaries, and complete reference outputs are provided in the [example guide (Chinese)](examples/README.md).

```bash
python scripts/smoke_infer.py \
  --image examples/data/pat03_head_ct.nii.gz \
  --case-id pat-03 --input-space native --confirm-hu --device cuda:0
```

Download the corresponding CT before running the example. These two selected cases
are functional demonstrations, not a complete accuracy validation set. Full training
checkpoints are not included in this repository.

Routine inference checks only the required model files; it does not require the
example images or the complete release inventory.

## Documentation

- [Inference guide (Chinese)](docs/INFERENCE.md): dependencies, inputs, outputs, model weights, and file verification.
- [Example guide (Chinese)](examples/README.md): two CT examples, report summaries, reference scores, and data provenance.

## Acknowledgements

We acknowledge the following open-source projects:

- [RADAR / Alibaba DAMO Academy](https://github.com/alibaba-damo-academy/damo-radar) (CC BY-NC-SA 4.0)
- [LAVIS](https://github.com/salesforce/LAVIS) (BSD 3-Clause License)
- [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) (Apache License 2.0)
- [dynamic-network-architectures](https://github.com/MIC-DKFZ/dynamic-network-architectures) (Apache License 2.0)
- [MONAI](https://github.com/Project-MONAI/MONAI) (Apache License 2.0)
- [Hugging Face Transformers](https://github.com/huggingface/transformers) (Apache License 2.0)
- [3D-ResNets-PyTorch](https://github.com/kenshohara/3D-ResNets-PyTorch) (MIT License)

The two example CT scans are from the
[UCLH Stroke EIT Dataset – Radiology Data](https://zenodo.org/records/1215676)
by Nir Goren, Thomas Dowrick, James Avery and David Holder (CC BY 4.0).
License texts are retained in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
Example data attribution is provided in [examples/README.md](examples/README.md).

## Intended use and license

The scores are research reference values, not calibrated disease probabilities.
The 0–1 values are computed as `sigmoid(raw_score / 0.07)`; 0.5 is not a validated
diagnostic threshold. External clinical accuracy has not been established. The
model must not replace medical diagnosis or be used for automated clinical decisions.
This repository does not provide training, report generation, lesion localization,
or segmentation outputs.

The project code is licensed under [CC BY-NC-SA 4.0](LICENSE). Third-party components
retain their respective terms; see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
The public example CTs are separately licensed under CC BY 4.0, without the root
license's non-commercial restriction being added to them.
