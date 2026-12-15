# CranioScope-12

**简体中文** | [English](README.en.md)

**颅脑 CT 十二项征象参考评分 · 仅推理发布候选 · 非商业研究用途**

CranioScope-12 将一份三维颅脑 CT（`.nii` / `.nii.gz`）转换为十二项结构化参考评分，
用于影像研究、推理结果复现和推理原型集成。模型从多尺度三维视觉特征中聚合整图表示，
与已导出的固定正负提示向量比较，无需在推理时输入报告、分割mask或运行文本编码器。

## 特点

- **一份CT，十二项输出：**固定项目顺序，多项可以同时响应。
- **独立推理：**代码无需依赖历史训练项目，配套权重从Hugging Face下载。
- **固定输入处理：**HU读取、重采样、裁剪和补齐规则明确，异常几何可拒绝评分并记录原因。
- **结果可追溯：**同时输出原始分数、0–1参考分数、输入质控、权重摘要和运行时信息。

## 快速开始

本GitHub仓库提供推理代码、模型配置、说明和参考输出；权重与示例CT托管在
[Hugging Face：medatai/CranioScope-12](https://huggingface.co/medatai/CranioScope-12)。
请先下载并按下表放置文件，保持文件名不变：

| 文件 | 下载地址 | 放置位置 |
|---|---|---|
| 推理权重 | [weights.pt](https://huggingface.co/medatai/CranioScope-12/resolve/main/weights/weights.pt?download=true) | `weights/weights.pt` |
| 配套配置（本仓库已附） | [model.json](https://huggingface.co/medatai/CranioScope-12/resolve/main/weights/model.json?download=true) | `weights/model.json` |
| 03号示例CT（可选） | [pat03_head_ct.nii.gz](https://huggingface.co/medatai/CranioScope-12/resolve/main/examples/data/pat03_head_ct.nii.gz?download=true) | `examples/data/pat03_head_ct.nii.gz` |
| 09号示例CT（可选） | [pat09_head_ct.nii.gz](https://huggingface.co/medatai/CranioScope-12/resolve/main/examples/data/pat09_head_ct.nii.gz?download=true) | `examples/data/pat09_head_ct.nii.gz` |

使用自己的CT只需下载权重；模型配置与权重应配套使用。浏览器下载后，必要时手动新建
`examples/data/`目录。若Hugging Face仓库为私有，需要使用有读取权限的账号登录。

已有兼容环境时，直接在本目录运行，无需安装本项目或重新配置环境。
使用Python 3.10，在自己的环境中按[requirements.txt](requirements.txt)安装依赖；
输入与操作步骤见[推理说明](docs/INFERENCE.md)。代码不会自动下载模型或安装依赖。

```bash
# 一份已确认的HU颅脑平扫CT，输出十二项评分
python scripts/smoke_infer.py \
  --image /path/to/head_ct.nii.gz \
  --case-id example001 --input-space native --confirm-hu --device cuda:0
```

成功时打印 `SINGLE_CT_INFERENCE_PASSED` 和结果位置。每次运行在 `outputs/` 下生成新目录：

| 文件 | 内容 |
|---|---|
| `scores.json` | 十二项原始及0–1参考分数、输入质控和运行时 |
| `scores.csv` | 十二行项目名称及分数 |
| `completion.json` | 功能测试状态、模型摘要和结果路径 |

只需JSON时也可直接调用：

```bash
mkdir -p outputs
python -m cranioscope12 infer --bundle weights \
  --image /path/to/head_ct.nii.gz --case-id example001 \
  --input-space native --confirm-hu --device cuda:0 \
  --output outputs/example001.json
```

默认不会覆盖已有结果。`--input-space native`用于原始HU NIfTI；不能输入MRI、定位片、
截图、窗宽窗位处理后的图像或未确认的增强序列。`--confirm-hu`是操作者确认，不是自动模态鉴定。

## 模型概况

模型先通过CT与报告的图文对比学习、脑区分割辅助任务学习影像表示，
再使用报告规则及文本复核得到的十二项弱标签进行疾病监督训练。
疾病训练使用33,421例训练病例，在经过患者曝光筛查的4,046例开发病例上选择模型。
推理仅保留整图视觉网络和固定提示向量，无需输入报告或分割结果。

既有内部测试主队列为4,024例，成功评分4,012例；十二项等权宏AUROC为0.9281，
宏AP为0.5838。各项效果不能仅凭宏平均概括，也不能将上述结果当作外部临床验证。

## 十二项输出

| 项目 | 输出键 |
|---|---|
| 颅内出血 | `intracranial_hemorrhage` |
| 脑梗死 | `cerebral_infarction` |
| 腔隙性脑梗死 | `lacunar_infarction` |
| 脑室扩大或脑积水 | `ventricular_enlargement` |
| 中线移位 | `midline_shift` |
| 颅内占位性病变 | `mass` |
| 脑萎缩 | `brain_atrophy` |
| 脑白质病变 | `white_matter_disease` |
| 脑水肿／肿胀 | `brain_edema_swelling` |
| 硬膜下／硬膜外积液 | `extraaxial_effusion` |
| 颅脑术后状态 | `cranial_postoperative` |
| 脑软化灶 | `encephalomalacia` |

“术后状态”是影像状态，不是疾病诊断。各项分数不要求相加为1。

## 模型与公开示例

- `weights/weights.pt`：从Hugging Face下载的精简整图推理权重，不纳入GitHub仓库。
- `weights/model.json`：疾病顺序、预处理契约、权重摘要及来源检查点标识。
- 两份示例CT来自[UCLH Stroke EIT Radiology Data](https://zenodo.org/records/1215676)，
  在Hugging Face提供下载，用于推理演示。影像独立遵循CC BY 4.0；作者署名、来源、许可、
  报告摘要和完整参考输出见[示例说明](examples/README.md)。

```bash
python scripts/smoke_infer.py \
  --image examples/data/pat03_head_ct.nii.gz \
  --case-id pat-03 --input-space native --confirm-hu --device cuda:0
```

运行上述示例前，请先下载对应CT。两例为选定的功能演示，不是完整准确性验证。
本仓库不包含完整训练检查点。

普通推理只检查所需模型文件，不要求保留示例影像或整包文件清单。

## 文档

- [推理说明](docs/INFERENCE.md)：环境、输入输出、权重与文件校验。
- [示例说明](examples/README.md)：两例CT、报告摘要、参考评分与数据来源。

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

## 使用范围与许可

分数是研究参考值，不是经校准的患病概率。0–1值采用 `sigmoid(raw_score / 0.07)`，
0.5不是已验证的诊断阈值。模型尚未证明外部临床准确性，不可替代医生诊断或用于自动临床决策。
本仓库不提供训练、报告生成、病灶定位或分割输出。

本项目代码采用[CC BY-NC-SA 4.0](LICENSE)，第三方内容保留各自条款，见
[第三方声明](THIRD_PARTY_LICENSES.md)。公开示例CT独立遵循CC BY 4.0，不附加非商业限制。
