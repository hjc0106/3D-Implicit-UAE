# 3D-Implicit-UAE · NVSV4-3DRAE-OW-V1

本分支在 NVS Dataset V4 的 MV-8 和 MV-16 上统一了 3DRAE 与 OneWorld 的数据读取、相机处理、训练和评测。两种模型分别在各自的 Python 环境中加载原生代码。A100 80 GB 实测覆盖 **8 组单卡微调和 12 组双卡阶段验收**，包含断点恢复、验证、测试和仅输入参考图与相机的推理。

[完整复现命令](docs/multiview-v4.md) · [初步结果](#results) · [保留的 V3 分支](https://github.com/hjc0106/3D-Implicit-UAE/tree/NVSV3-3DRAE-OW-V1)

| 入口 | 3DRAE | OneWorld |
|---|---|---|
| [单卡微调](docs/multiview.md) | 训练 neck 和 RGB 解码器，再训练全量 3DDiT | 微调 RAE，再微调生成器输出头等模块 |
| [原生多卡流程](docs/official.md) | DDP 训练 RAE、导出 EMA、统计 latent、DDP 训练 3DDiT | DDP 训练 RAE、统计 latent、FSDP 训练 DiT + CVC、MDF 联合训练、DMD2 蒸馏 |

首次运行建议先做数据审计，再选一组单卡微调。需要复现各阶段的权重传递和分布式训练时，使用双卡验收脚本。两套入口的断点格式不同，实验目录分开存放。

## 1. 安装环境

使用 Linux、Bash、Git、GNU patch、uv、Conda 和支持 CUDA 的 NVIDIA 驱动。编译 gsplat 时还需要匹配的 CUDA Toolkit 和 C++ 编译器。以下命令从本仓根目录执行，假定两个原仓与本仓同级。已有原仓的机器请跳过克隆和切换版本，保留本地修改。

```bash
export UNI3D_CODES="$(dirname "$PWD")"
export THREEDRAE_PYTHON="$UNI3D_CODES/3DRAE/.venv/bin/python"
git clone https://github.com/hjc0106/3DRAE.git "$UNI3D_CODES/3DRAE"
(cd "$UNI3D_CODES/3DRAE" && git checkout 5ffe54c && uv sync --python 3.10)

ow="$UNI3D_CODES/OneWorld"
git clone https://github.com/SensenGao/OneWorld.git "$ow"
git -C "$ow" checkout ebd6f31
mkdir -p "$ow/weights"
git clone https://github.com/yyfz/Pi3.git "$ow/weights/Pi3-source"
git clone https://github.com/facebookresearch/vggt.git "$ow/weights/VGGT-source"
git -C "$ow/weights/VGGT-source" checkout a288dd0f14786c93483e45524328726ab7b1b4ce
conda create -y -n oneworld python=3.10
conda activate oneworld
export ONEWORLD_PYTHON="$(command -v python)"
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r "$ow/requirements.txt" -r "$ow/infer/requirements.txt" \
  numpy==1.26.4 gsplat==1.4.0 diffusers==0.39.0 transformers==4.57.6 huggingface-hub==0.36.2 pyyaml
```

启动脚本默认离线加载。先下载完整权重，OneWorld 也会使用 3DRAE 的 LPIPS 文件。本仓不含数据集和模型权重。V4 中附带的 3DGS 资产无法代替下面的模型权重。

```bash
hf download tracywei/3drae --local-dir "$UNI3D_CODES/3DRAE/checkpoints"
hf download Sensen02/OneWorld --local-dir "$ow/weights/OneWorld"
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir "$ow/weights/Wan2.1-T2V-1.3B"
hf download yyfz233/Pi3X --local-dir "$ow/weights/Pi3X"
```

验收机使用已有环境和 gsplat 1.4.0+pt24cu121。OneWorld 工作树已有 [本地改动记录](scripts/repo_baseline.txt)，涉及 infer/infer.py 和 oneworld/rae/gaussian_adapter.py。这些外部修改未随本仓发布，尚未在全新安装下复验。多卡入口运行时对原仓训练脚本应用版本相关补丁，保持原仓只读。

## 2. V4 数据结构

V4 包含 WHU-OMVS、MatrixCity、Rubble 和 SciArt，共 18,706 条序列、149,616 张独立的 512 × 512 裁剪图。训练直接读取 JSONL、RGB 和相机。迁移数据时使用 `rsync -a` 等保留相对软链接的方式。

```text
nvs_dataset_v4/
├── manifest.json、statistics.json、acceptance.json
├── source/                    # 原始图像、相机、已有三维资产
└── subsets/
    ├── mv8/
    │   ├── images/            # 共享图像池
    │   └── train.jsonl、val.jsonl、test.jsonl
    ├── mv16/
    │   ├── images -> ../mv8/images
    │   └── train.jsonl、val.jsonl、test.jsonl
    └── 3dgs/index.jsonl       # 通过 gs_key 关联高斯模型及分块
```

| 子集 | 训练 | 验证 | 测试 | RAE 参考 + 目标 | 单图生成输入 + 目标 |
|---|---:|---:|---:|---:|---:|
| MV-8 | 7,992 | 2,005 | 2,372 | 4 + 4 | 1 + 7 |
| MV-16 | 4,347 | 982 | 1,008 | 8 + 8 | 1 + 15 |

MV-8 覆盖四个来源。MV-16 训练集包含 4,330 条 WHU 和 17 条 SciArt，验证和测试均来自 WHU。每行是一组多视角样本，包含 `dataset`、`scene`、`tile`、`object`、`split` 和 `views`。视角按前半参考、后半目标排列，每个视角包含相对根目录的 `image`、像素内参 `K`、OpenCV 位姿 `c2w/w2c`、相机编号和帧序号，平移单位为米。

**启动脚本仍默认使用 V3**，运行 V4 时务必传入数据根目录。下方使用验收机路径，其他机器请改为实际位置。审计检查六份清单、共享图像引用、划分泄漏、裁剪范围和相机几何，并对每份清单抽样解码。

```bash
export DATA=/datacc05/hongjiacheng/3dgs-scene-data/nvs_dataset_v4
./scripts/mv.sh audit --root "$DATA"
```

## 3. 单卡训练与推理

在同一 Bash 会话中执行。以下以 3DRAE MV-8 为例，OneWorld 使用 `model=oneworld`，MV-16 使用 `v=16`。每个新实验使用空目录。

```bash
export CUDA_VISIBLE_DEVICES=0
model=3drae
v=8
out="runs/v4/single/$model/mv$v"
args=(--views "$v" --root "$DATA")
./scripts/mv.sh "$model" train "${args[@]}" --stage 1 --out "$out/rae" \
  --steps 2 --val-every 1 --limit 1
./scripts/mv.sh "$model" train "${args[@]}" --stage 2 --out "$out/dit" \
  --rae "$out/rae/best.pt" --steps 2 --val-every 1 --limit 1
eval_args=("${args[@]}" --stage 2 --out "$out/dit" --checkpoint "$out/dit/best.pt")
./scripts/mv.sh "$model" test "${eval_args[@]}" --limit 1
./scripts/mv.sh "$model" infer "${eval_args[@]}" --split test --index 0
```

第一阶段按验证 PSNR 保存最佳权重，第二阶段冻结该 RAE。请保留第一阶段的 best.pt，恢复时会核对文件摘要。续训时给对应训练命令加上 `--checkpoint "$out/dit/last.pt"`（第二阶段示例），并提高累计步数。单卡沿用发布版 latent 统计量。测试读取真值计算 PSNR，去掉 --limit 可跑完整划分。推理只读取参考 RGB 和相机，预测拼图及相机顺序保存在 infer_test_N/，测试对照图在 test_N/。

## 4. 原生多卡训练与推理

以下双卡脚本会依次完成所有训练阶段、统计、恢复检查、验证、测试和独立推理。每组 3DRAE 建议预留至少 40 GiB 磁盘，OneWorld 至少 80 GiB。

```bash
export CUDA_VISIBLE_DEVICES=0,1
for v in 8 16; do
  ./scripts/verify_official.sh 3drae "$v" "runs/v4/check/rae$v" "$DATA"
done
for v in 8 16; do
  ./scripts/verify_official.sh oneworld "$v" "runs/v4/check/ow$v" "$DATA"
done
```

以下是逐阶段短跑命令。改为 `v=16` 即可切换子集。要复用已有实验进行推理，只执行对应的变量设置和 infer 命令，并将 --out 指向已有实验目录。正式训练使用完整数据，移除训练和统计的 --steps 以使用原生训练计划及完整统计。验收机遇到 NCCL 通信阻塞时使用了 `export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1`。

### 3DRAE 两阶段

```bash
export CUDA_VISIBLE_DEVICES=0,1
v=8
a=(--views "$v" --root "$DATA" --out "runs/v4/native/rae$v")
./scripts/official.sh 3drae train "${a[@]}" --gpus 2 --stage 1 --steps 2 --pretrained
./scripts/official.sh 3drae stats "${a[@]}" --gpus 2 --steps 2
./scripts/official.sh 3drae train "${a[@]}" --gpus 2 --stage 2 --steps 2 --pretrained
./scripts/official.sh 3drae test "${a[@]}" --stage 2 --limit 1
./scripts/official.sh 3drae infer "${a[@]}" --stage 2 --split test --index 0
```

第一阶段导出 neck 和 decoder 的 EMA 权重。统计完成后，第二阶段加载它们及 stats.safetensors，训练并导出 3ddit.safetensors。推理可用单卡，采用 10 步 ODE 采样。

### OneWorld 四阶段

```bash
export CUDA_VISIBLE_DEVICES=0,1
v=8
a=(--views "$v" --root "$DATA" --out "runs/v4/native/ow$v" --gpus 2)
./scripts/official.sh oneworld train "${a[@]}" --stage 1 --steps 2 --pretrained
./scripts/official.sh oneworld stats "${a[@]}" --steps 2
./scripts/official.sh oneworld train "${a[@]}" --stage 2 --steps 1 --pretrained
./scripts/official.sh oneworld train "${a[@]}" --stage 3 --steps 2
./scripts/official.sh oneworld train "${a[@]}" --stage 4 --steps 5
./scripts/official.sh oneworld test "${a[@]}" --stage 4 --limit 1
./scripts/official.sh oneworld infer "${a[@]}" --stage 4 --split test --index 0
```

第二、三阶段需要偶数张卡。第三阶段步数从第二阶段累计。第四阶段每五次更新包含一次生成器更新和四次 fake score 更新。分片恢复与推理保持训练卡数，第二至四阶段恢复时优化器重置。V4 多视角清单没有自然语言标注，训练使用 UMT5 编码区域模板，评测使用空提示词。原生流程从首图生成 4 或 8 个 latent 视角，再渲染其余相机。

<a id="results"></a>
## 5. 初步结果

以下为测试集首条序列的逐帧平均 PSNR（dB）。MV-8 测试样本来自 Rubble，MV-16 来自 WHU。样本、输入视角和预处理不同，短跑结果仅用于检查流程，不能据此评价收敛或泛化能力。

[单卡记录](docs/results/v4-single.json)中每阶段训练一步后恢复至第二步。[双卡记录](docs/results/v4-official.json)中 3DRAE 每阶段训练两步，第一阶段提前开启对抗训练。OneWorld 四阶段依次更新 2、1、1、5 次。每个双卡实验用 4 条训练序列统计 latent，每阶段各取 1 条验证和测试序列。最终 20 组测试预测与独立推理 PNG 的最大像素差均为 0。

| 模型及阶段 | 单卡 MV-8 | 单卡 MV-16 | 双卡 MV-8 | 双卡 MV-16 |
|---|---:|---:|---:|---:|
| 3DRAE RAE | 18.93 | 24.38 | 18.37 | 23.70 |
| 3DRAE 3DDiT | 14.84 | 21.79 | 11.78 | 12.08 |
| OneWorld RAE | 11.77 | 23.36 | 11.61 | 22.56 |
| OneWorld DiT + CVC | 12.88 | 17.79 | 9.87 | 21.73 |
| OneWorld MDF | — | — | 12.88 | 16.48 |
| OneWorld DMD2 | — | — | 12.76 | 16.60 |

单卡 OneWorld 第二阶段只微调输出头等模块，双卡训练全量 DiT。MDF 和 DMD2 仅在原生多卡入口提供。

### 双卡测试样图

每张图从上到下依次为参考图、目标真值和模型预测。单图生成时首行重复展示同一张输入。

**3DRAE · MV-8 · 第一阶段重建**，4 张参考图预测 4 个目标视角。

![3DRAE MV-8 重建](docs/results/v4-3drae-mv8.png)

**OneWorld · MV-8 · 第四阶段蒸馏**，单张参考图预测 7 个目标视角。

![OneWorld MV-8 新视角生成](docs/results/v4-oneworld-mv8.png)

MV-16 每张图包含 15 个目标视角，点击查看原图。[3DRAE 第二阶段](docs/results/v4-3drae-mv16.png) · [OneWorld 第四阶段](docs/results/v4-oneworld-mv16.png)

## 6. 代码与回归检查

[统一数据和单卡训练](src/uni3d/multiview/) 与 [原生多卡编排](src/uni3d/official/) 分开维护。原有 [模块契约](src/uni3d/contracts/) 和 [模型适配器](src/uni3d/adapters/) 保留，VGGT-Diff 仅参与原有模块实验。更多断点参数和输出格式见[单卡手册](docs/multiview.md)和[多卡手册](docs/official.md)。

```bash
UNI3D_TEST_ROOT="$DATA" OMP_NUM_THREADS=2 PYTHONPATH=src "$THREEDRAE_PYTHON" -B -m unittest discover -s tests -p 'test_*.py'
```
