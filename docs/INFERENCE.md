# 推理说明

## 安装依赖

使用Python 3.10，在自己的环境中执行：

```bash
python -m pip install -r requirements.txt
```

依赖版本和PyTorch CUDA安装源统一列在根目录`requirements.txt`中。已有兼容环境可跳过安装。
以下命令在仓库根目录运行。

## 准备模型与可选示例

GitHub只存放推理代码与小型配置文件。下载地址和放置路径见
[README的快速开始](../README.md#快速开始)，完整资源托管在
[Hugging Face](https://huggingface.co/medatai/CranioScope-12)。
至少需要`weights/weights.pt`及配套`weights/model.json`；使用自己的CT无需下载示例。
按说明放好文件后，下面的推理命令无需修改。下载私有仓库文件需要对应读取权限。

## 输入要求

- 一份三维颅脑平扫CT，格式为`.nii`或`.nii.gz`，体素值为HU。
- 不支持MRI、定位片、截图、已窗宽窗位归一化图像、DICOM目录或四维序列。
- `--confirm-hu`是操作者确认，不会自动判定模态、增强状态或检查范围。
- `native`用于原始HU NIfTI；只有已经按本模型契约重采样的HU数据才使用`resampled`。
- XYZ解剖轴应对应左右、前后、上下。异常轴序、剪切仿射、过长范围或过量裁剪可能拒绝评分。

固定处理为：XYZ间距`[1,1,2] mm`，三次插值及int16截断，转为ZYX，尾端补齐后中心裁剪至
`[96,256,384]`。HU截断至`[-20,100]`并归一化；仅补齐区置零，真实0 HU保留为1/6。
几何筛查不保证所有脑部和病灶均完整覆盖。

## 单例推理

```bash
python scripts/smoke_infer.py \
  --image /path/to/head_ct.nii.gz \
  --case-id example001 --input-space native --confirm-hu --device cuda:0
```

程序在加载时检查权重、固定提示及模型配置，再运行推理，检查十二项分数完整且有限，并在终端打印结果。
成功时显示`SINGLE_CT_INFERENCE_PASSED`，结果保存在新的`outputs/single_ct_随机字符/`目录：

| 文件 | 内容 |
|---|---|
| `scores.json` | 十二项原始及0–1参考分数、输入质控、权重摘要、运行时 |
| `scores.csv` | 十二行项目名称与两种分数 |
| `completion.json` | 功能测试状态及结果路径 |

可通过`--output-dir /path/to/new_directory`指定一个尚不存在的结果目录。
若只需JSON，可直接调用底层入口：

```bash
mkdir -p outputs
python -m cranioscope12 infer --bundle weights \
  --image /path/to/head_ct.nii.gz --case-id example001 \
  --input-space native --confirm-hu --device cuda:0 \
  --output outputs/example001.json
```

不会覆盖已有输出。输入或计算失败时，保留失败原因，分数为null，进程返回非零退出码。
不要把拒绝评分的病例当作阴性。CPU推理可选择`--device cpu`。

## 分数解释

`scores`是图像特征与固定正负提示差向量的内积，可以为负数。
`reference_scores_01`使用`sigmoid(raw_score / 0.07)`映射到0–1，两者保留相同排序。
这些是未经概率校准的参考分数，0.5不是已验证的诊断阈值，各项也不要求相加为1。
提示向量已固化在权重中，修改`prompts.json`不会重新编码提示，而会触发校验失败。

## 权重与文件检查

`weights/weights.pt`为十二项评分的推理权重，应与`weights/model.json`及固定提示文件配套使用。

权重SHA256：`ddabfd6e1f6832a66622f0c7a6f3277718190683649eb65d44935a2d85ed8725`。

```bash
# 只检查模型权重、提示、任务顺序和几何契约
python -m cranioscope12 verify --bundle weights

# 可选：检查GitHub代码清单和SHA256，不要求已下载权重或示例
python scripts/verify_release.py --strict
```

`release_manifest.json`记录GitHub代码与配置文件的SHA256；权重和示例的下载地址及摘要
另列在`external_artifacts`中。清单不参与评分计算，普通推理无需读取它。

`smoke_infer.py`和直接`infer`在加载时校验所选权重、固定提示、任务顺序和几何配置。
输入几何及输出有限性检查仍会执行。新建`.venv/`、编辑文档或保留自己的文件不会阻止推理。

`python scripts/verify_release.py --strict`只检查代码与配置，未下载权重时也能执行。
下载到约定路径的三份外部二进制文件不纳入代码清单；需要检查模型时，使用上面的
`python -m cranioscope12 verify --bundle weights`。修改发行文件后由维护者更新清单。
文本统一使用LF换行。

下载权重和示例影像时应取得实际二进制文件，而非Git LFS指针。
参考评分见[示例说明](../examples/README.md)。不同设备和依赖版本可能产生数值差异。
功能运行成功不代表临床准确性已验证。
