# 布料样本库说明
本目录用于存放多模态布料检索系统所需的本地布料样本图片。
出于版权与仓库体积考虑，本仓库不包含真实布料数据库图片。  在运行检索脚本前，请手动准备布料样本，并放入 `fabric_db/` 目录下。
## 推荐目录结构
```text
fabric_db/
├── fabric_06_baitang.jpg
├── fabric_09_baowenmeigui.jpg
├── fabric_24_lvbouwen.jpg
├── ganrao_01_xxx.jpg
└── wugan_01_xxx.jpg

## 布料样本库说明
本目录用于存放多模态布料检索系统所需的本地布料样本图片。
出于版权与仓库体积考虑，本仓库不包含真实布料数据库图片。  在运行检索脚本前，请手动准备布料样本，并放入 `fabric_db/` 目录下。

## 推荐目录结构
```text
fabric_db/
├── fabric_06_baitang.jpg
├── fabric_09_baowenmeigui.jpg
├── fabric_24_lvbouwen.jpg
├── ganrao_01_xxx.jpg
└── wugan_01_xxx.jpg

## 命名规则
建议按照以下规则命名：

fabric_*.jpg：有效布料样本；
ganrao_*.jpg：干扰样本，用于测试检索鲁棒性；
wugan_*.jpg：无关样本，用于测试无关项过滤能力。

当前检索脚本中包含轻量级业务先验：
```python
STYLE_CLUSTER_KEYWORDS = ["baowen", "meigui", "rose"]
INVALID_PREFIX = ("ganrao", "wugan")

因此，如果希望复现项目中的“豹纹玫瑰风格簇”检索实验，可以准备包含 baowen、meigui 或 rose 关键词的样本文件名，例如：
fabric_09_baowenmeigui.jpg

## 图片要求

支持 .jpg、.jpeg、.png 格式；
建议每张图片只包含一个主要布料或服装纹理；
尽量避免水印、文字、边框和复杂背景；
图片尺寸不需要完全一致，脚本会进行 CLIP 预处理。

## 与代码的关系
默认检索脚本：
src/retrieval/fabric_search_ab_final.py

会读取本目录下的图片，并使用 CLIP ViT-B/32 提取图像特征。
脚本会将 Top-K 检索结果导出为：
search_results.json