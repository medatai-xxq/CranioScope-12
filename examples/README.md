# 公开CT推理示例

本目录保留两份示例的报告摘要、数据来源和完整十二项参考输出；CT影像从
[Hugging Face](https://huggingface.co/medatai/CranioScope-12/tree/main/examples/data)单独下载，
分别放到`examples/data/pat03_head_ct.nii.gz`及`examples/data/pat09_head_ct.nii.gz`。
这些材料用于验证推理流程，
不是随机抽样的验证集，也不表示每项输出均正确。

## 数据来源与许可

**Nir Goren、Thomas Dowrick、James Avery、David Holder：
[UCLH Stroke EIT Dataset – Radiology Data](https://zenodo.org/records/1215676)。**
DOI：[10.5281/zenodo.1215676](https://doi.org/10.5281/zenodo.1215676)。
数据遵循[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，
全文见[LICENSE-CC-BY-4.0.txt](LICENSE-CC-BY-4.0.txt)，不附加根目录的非商业限制。

相关论文：Goren, N. et al. *Multi-frequency electrical impedance tomography and neuroimaging
data in stroke patients*. Scientific Data 5, 180112 (2018).
[论文DOI](https://doi.org/10.1038/sdata.2018.112)。

影像仅重命名，压缩文件内容未改动；原始路径与SHA256见[sources.json](sources.json)。
报告摘要是CT内容的转述与翻译，不含检查编号、日期或MRI描述，不是独立医学标注。
原PDF和采集JSON不在本目录。数据作者不为本模型背书。

| 示例文件 | 来源压缩包 | 参考输出 |
|---|---|---|
| `data/pat03_head_ct.nii.gz` | `Patient_Reports_03.zip` | [pat-03.json](expected/pat-03.json) |
| `data/pat09_head_ct.nii.gz` | `Patient_Reports_09.zip` | [pat-09.json](expected/pat-09.json) |

## 运行

先按[README下载说明](../README.md#快速开始)准备权重和对应CT，再在仓库根目录执行：

```bash
python scripts/smoke_infer.py \
  --image examples/data/pat03_head_ct.nii.gz \
  --case-id pat-03 --input-space native --confirm-hu --device cuda:0

python scripts/smoke_infer.py \
  --image examples/data/pat09_head_ct.nii.gz \
  --case-id pat-09 --input-space native --confirm-hu --device cuda:0
```

程序打印十二项分数，并在`outputs/`下新建结果目录。参考输出来自固定权重的既有H200运行，
保留全部十二项；跨设备不保证逐位相同。0–1数值不是校准概率，也不提供自动诊断阈值。

## CT报告摘要

**pat-03：**原`Patient03.pdf`的Report A描述左侧旁中央小叶脑内血肿、周围水肿和局部脑沟受压，
另有少量白质低密度改变。出血0.989、水肿0.988与描述方向吻合；中线移位0.893、术后0.793
没有该CT报告的直接确认。局部占位效应不能直接当作中线移位或确定肿瘤。

**pat-09：**原`Patient09.pdf`的Report A描述右侧MCA供血区急性梗死及轻度局部占位效应，
无急性颅内出血、中线移位或脑积水。梗死0.803、出血0.130、中线移位0.032与描述方向吻合；
腔梗0.710、萎缩0.905、白质病变0.943未由该CT报告分别确认。
无脑积水不等于无脑室扩大。摘要与这些分数均不能替代完整报告或临床阅片。
