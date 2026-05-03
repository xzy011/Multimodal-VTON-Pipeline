# Multimodal VTON Pipeline: 解耦式多模态虚拟试穿与检索系统

![Python](https://img.shields.io/badge/Python-3.10-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-EE4C2C.svg)
![ComfyUI](https://img.shields.io/badge/ComfyUI-v0.7.0-green.svg)
![CUDA](https://img.shields.io/badge/CUDA-11.8-76B900.svg)

## 🎯 项目概述 (Project Overview)

本项目是一个在极限算力约束（RTX 3060 6GB VRAM）下构建的**多模态虚拟试穿（Virtual Try-On, VTON）全链路 Pipeline**。

系统摒弃了传统的“端到端黑盒生成”模式，采用**​“以确定的检索系统驱动不确定的生成系统”​**的架构理念。通过整合 CLIP 多模态检索、动态 Mask 形态学工程、ComfyUI API 异步调度以及 Human-in-the-Loop (HITL) 交互机制，实现了从“语义理解”到“自动化渲染”的商用级逻辑闭环。

---

## 🏗️ 系统架构 (System Architecture)

本项目实现了算法、控制流与配置的完全解耦：确保在受限硬件下的高可用性与稳定性：

1. **多模态意图检索层（Retrieval Layer）​**：基于 CLIP (ViT-B/32) 双塔架构，提取人物 ROI 视觉特征与用户 Text Prompt 语义特征，进行加权融合后，在统一高维空间内完成布料簇的 Top-K 召回。
2. **HITL 人工决策层（Decision Layer）​**：通过跨平台 Jupyter UI (`ipywidgets`) 实现异步图像渲染。解决纯算法在“审美偏好”上的语义对齐缺失，输出唯一确定的 `Fabric_ID`。
3. **异步生成执行层（Execution Layer）​**：将 ComfyUI 降级为 Headless 算力后端。通过 Python 脚本动态拦截并篡改 JSON Workflow，将前端决策毫秒级注入底层 Inpainting 队列，实现前后端分离。

```text
Multimodal-VTON-Pipeline/
├── inputs/                    # 视觉输入样例 (person.jpg, mask.png)
├── src/                       # 核心业务逻辑
│   ├── mask_engineering/      # Mask 形态学与大模型兜底处理 (maskmaker.py)
│   ├── retrieval/             # CLIP 多模态检索大脑 (fabric_search_ab_final.py)
│   └── controller/            # VTON API 异步驱动引擎 (vton_pipeline.py)
├── notebooks/                 # HITL 人工决策交互 UI (human_decision_ui.ipynb)
├── workflows/                 # ComfyUI 底层算子拓扑图 (workflow_vton_0420.json)
└── requirements.txt           # 核心依赖环境

---

##  核心工程实践与技术亮点 (Engineering Highlights)

### 1. 极限算力约束下的环境治理与热补丁 (VRAM & Environment Governance)
针对 6GB 显存极易 OOM 及上游框架 API 漂移（ABI 冲突）问题，实施了严格的版本治理：
* **版本锚定**：锁定 `PyTorch 2.1.0 + cu118` 与 `ComfyUI v0.7.0`，启用 `--lowvram` 与 FP16 半精度推理，将端到端重绘耗时压缩至 **13.94s**。
* **源码级热补丁 (Hotpatching)​**：拒绝盲目升级破坏算力基座。针对新版隐式依赖 `torch.compiler` 导致的崩溃，通过 `sed` 命令对底层 `model_management.py` 执行运行时补丁注入，强制绕过编译检查。

### 2. 多模态特征融合与轻量级重排 (Multimodal Fusion & Re-ranking)
* **ROI 提取与对齐**：使用 Mask 裁剪原图提取精确的服装 ROI（Region of Interest），剔除背景干扰。
* **特征加权融合**：在向量空间中采用 `0.6 * Vision_Feature + 0.4 * Text_Feature` 的策略，兼顾视觉纹理的保真度与语言意图的泛化性。
* **业务重排**：引入轻量级 Re-rank 逻辑，对同风格簇（如 `baowen`）的候选布料进行权重补偿，提升了检索系统的业务可用性。

### 3. 工程边界妥协与 HITL (Engineering Trade-offs & HITL)
* 在 Mask 提取阶段，通用语义分割模型（DeepLabV3+）在处理“手持手机于身体正前方”的复杂 2.5D 前景遮挡时，出现严重语义粘连。
* **工程决断**：果断停止无意义的算法内卷（放弃 V1-V6 的纯代码死磕），引入**大语言模型（豆包）+ 人工标注兜底**的 HITL 机制。明确二维 Mask 的物理局限性，通过业务妥协保障了最终出图的视觉保真度。

### 4. 拓扑图 API 化与跨进程调度 (API-Driven Pipeline)
* 摒弃 Web UI 的手动操作，重构出 `vton_pipeline.py` 与 `human_decision_ui.ipynb`。
* 跨进程通信：通过 `search_results.json` 实现检索端与 UI 端的数据流转。
* 动态注入：在 UI 端确立决策后，精准寻址并篡改 `workflow_vton_0420.json` 中的 `LoadImage` 节点（Node ID: 6），通过 HTTP Requests 提交异步队列，实现全代码驱动的自动化 Pipeline。

---
##  核心复盘：Mask 掩码工程的演进与边界妥协
在解决“复杂 2.5D 前景遮挡（手持手机于胸前）”的换装难题时，本项目经历了三个阶段的工程演进，最终确立了商用级的解决方案：

* **Phase 1（算法基线）​**：采用原生 `DeepLabV3+` 进行语义分割。发现通用模型在处理“豹纹”等复杂纹理时极易产生内部空洞，且无法剥离贴合躯干的手臂。
* **Phase 2（视觉工程优化）​**：引入 `OpenCV` 形态学闭运算（填补空洞）与高斯羽化（平滑接缝），并尝试使用 `GrabCut` 算法与 HSV 色彩空间聚类强制分离肤色。该方案解决了边缘锯齿，但在强光影遮挡下仍存在语义粘连。
* **Phase 3（工程决断与 HITL 兜底）​**：明确了“二维 Mask 无法完美解析三维深度关系”的物理局限性。果断停止纯 CV 算法的内卷，引入 **大语言模型（豆包）预处理 + 人工标注（HITL）​** 的兜底机制。将“不确定的算法生成”转化为“确定的人工确认”，完美保留了前景手臂与手机，实现了 100% 的视觉保真度。

## 输入素材说明

本目录用于存放本地虚拟试穿（VTON）流程所需的输入素材。

出于隐私与版权考虑，本仓库不包含真实人物照片、真实 Mask 文件或参考服装图片。  
在运行工作流前，请手动准备以下文件，并放入 `inputs/` 目录下：

```text
inputs/
├── person.jpg   # 待换装的人物原图
├── mask.png     # 局部重绘 Mask，尺寸必须与 person.jpg 完全一致
└── qipao.jpg    # 参考服装 / 参考布料图片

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
其中 fabric_*.jpg 表示有效布料样本，ganrao_*.jpg 表示干扰样本，wugan_*.jpg 表示无关样本。具体说明见 fabric_db/README.md。

##  快速开始 (Quick Start)

### 1. 环境准备
```bash
conda create -n ai_infra_vton python=3.10
conda activate ai_infra_vton
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

### 2. 运行完整 Pipeline
## 选项 A：带人工决策的交互式流程 (推荐)​
```bash
cd ComfyUI
# 1. 执行多模态检索，生成 Top-K 候选池
python src/retrieval/fabric_search_ab_final.py

# 2. 打开 Jupyter Notebook 进行人工决策与自动化渲染
jupyter notebook notebooks/human_decision_ui.ipynb

## 选项 B：全自动化 Headless 注入执行
```bash
# 直接通过 Python OOP 引擎拦截配置并驱动换装
python src/controller/vton_pipeline.py


