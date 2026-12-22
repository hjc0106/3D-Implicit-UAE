# 3D-Implicit-UAE · NVSV3-3DRAE-OW-V1

本版本在 WHU-OMVS V3 的 MV-8 和 MV-16 上接入 3DRAE 与 OneWorld。两种模型共用数据清单、相机处理和评测接口，分别在自己的 Python 环境中加载原生代码。已经在 A100 80 GB 上完成单卡和单机双卡短程训练、恢复、验证、测试与推理。

| 入口 | 3DRAE | OneWorld |
|---|---|---|
| [单卡微调](docs/multiview.md) | 训练 neck 和 RGB 解码器，再训练全量 3DDiT | 微调 RAE，再微调生成器输出头等模块 |
| [原生多卡流程](docs/official.md) | DDP 训练 RAE、导出 EMA、统计 latent、DDP 训练 3DDiT | DDP 训练 RAE、统计 latent、FSDP 训练 DiT + CVC、MDF 联合训练、DMD2 蒸馏 |

第一次测试建议先用轻量包跑单卡。需要复现各阶段的权重传递和分布式训练时，使用双卡验收脚本。两套入口的断点格式不同，实验目录分开存放。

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

启动脚本默认离线加载。先下载完整权重，OneWorld 也会使用 3DRAE 的 LPIPS 文件。数据包和 Git 仓库均不含模型权重。

```bash
hf download tracywei/3drae --local-dir "$UNI3D_CODES/3DRAE/checkpoints"
hf download Sensen02/OneWorld --local-dir "$ow/weights/OneWorld"
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir "$ow/weights/Wan2.1-T2V-1.3B"
hf download yyfz233/Pi3X --local-dir "$ow/weights/Pi3X"
```

验收机使用已有环境和 gsplat 1.4.0+pt24cu121。OneWorld 工作树已有 [本地改动记录](scripts/repo_baseline.txt)，涉及 infer/infer.py 和 oneworld/rae/gaussian_adapter.py。这些外部修改未随本仓发布，尚未在全新安装下复验。多卡入口运行时对原仓训练脚本应用版本相关补丁，保持原仓只读。

## 2. V3 数据

解压单独分发的 nvs_dataset_v3.zip 或 nvs_dataset_v3_smoke.zip。将 DATA 指向直接包含 images 和 subsets 的目录。轻量包每种视角有训练、验证、测试各 2、1、1 条序列，共 96 张图。

```text
nvs_dataset_v3/
├── images/whu_area*/…/*.png          # 512 × 512
└── subsets/
    ├── mv8_{train,val,test}.jsonl    # 三份清单
    └── mv16_{train,val,test}.jsonl   # 三份清单
```

每行是一条序列，包含 scene、tile、object、split 和 views。每个视角记录 image 相对路径、内参 K、位姿 c2w 和 w2c、camera 与 frame。完整包共 18,499 条序列，使用 147,960 张不同的图像。

| 子集 | 训练 area1、5 | 验证 area4 | 测试 area6 | RAE 参考 + 目标 | 单图推理参考 + 目标 |
|---|---:|---:|---:|---:|---:|
| MV-8 | 7,826 | 1,994 | 2,359 | 4 + 4 | 1 + 7 |
| MV-16 | 4,330 | 982 | 1,008 | 8 + 8 | 1 + 15 |

```bash
export DATA="$UNI3D_CODES/matrixcity-gs-standard/data/nvs_dataset_v3"
./scripts/mv.sh audit --root "$DATA"
```

## 3. 单卡训练与推理

在同一 Bash 会话中执行。将 model 改为 oneworld 或将 v 改为 16 即可切换组合。每个新实验使用空目录。

```bash
export CUDA_VISIBLE_DEVICES=0
model=3drae
v=8
out="runs/single/$model/mv$v"
args=(--views "$v" --root "$DATA")
./scripts/mv.sh "$model" train "${args[@]}" --stage 1 --out "$out/rae" \
  --steps 2 --val-every 1 --limit 1
./scripts/mv.sh "$model" train "${args[@]}" --stage 2 --out "$out/dit" \
  --rae "$out/rae/best.pt" --steps 2 --val-every 1 --limit 1
eval_args=("${args[@]}" --stage 2 --out "$out/dit" --checkpoint "$out/dit/best.pt")
./scripts/mv.sh "$model" test "${eval_args[@]}" --limit 1
./scripts/mv.sh "$model" infer "${eval_args[@]}" --split test --index 0
```

续训时给对应训练命令加上 `--checkpoint "$out/dit/last.pt"`（第二阶段示例），并提高累计步数。单卡沿用发布版 latent 统计量。测试读取真值计算 PSNR，去掉 --limit 可跑完整划分。推理只读取参考 RGB 和相机，预测拼图及相机顺序保存在 infer_test_N/，测试对照图在 test_N/。

## 4. 双卡训练与推理

以下脚本会依次完成所有训练阶段、统计、恢复检查、验证、测试和独立推理。每组 3DRAE 建议预留至少 40 GiB 磁盘，OneWorld 至少 80 GiB。

```bash
export CUDA_VISIBLE_DEVICES=0,1
for v in 8 16; do
  ./scripts/verify_official.sh 3drae "$v" "runs/check/rae$v" "$DATA"
  ./scripts/verify_official.sh oneworld "$v" "runs/check/ow$v" "$DATA"
done
```

如需逐阶段控制，下面给出独立的短跑示例。正式训练使用完整数据，移除训练和统计的 --steps 以使用原生训练计划及完整统计。验收机遇到 NCCL 通信阻塞时使用了 `export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1`。

### 3DRAE 两阶段

```bash
export CUDA_VISIBLE_DEVICES=0,1
v=8
a=(--views "$v" --root "$DATA" --out "runs/native/rae$v")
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
a=(--views "$v" --root "$DATA" --out "runs/native/ow$v" --gpus 2)
./scripts/official.sh oneworld train "${a[@]}" --stage 1 --steps 2 --pretrained
./scripts/official.sh oneworld stats "${a[@]}" --steps 2
./scripts/official.sh oneworld train "${a[@]}" --stage 2 --steps 1 --pretrained
./scripts/official.sh oneworld train "${a[@]}" --stage 3 --steps 2
./scripts/official.sh oneworld train "${a[@]}" --stage 4 --steps 5
./scripts/official.sh oneworld test "${a[@]}" --stage 4 --limit 1
./scripts/official.sh oneworld infer "${a[@]}" --stage 4 --split test --index 0
```

第二、三阶段需要偶数张卡。第三阶段步数从第二阶段累计。第四阶段每五次更新包含一次生成器更新和四次 fake score 更新。分片恢复与推理保持训练卡数，第二至四阶段恢复时优化器重置。V3 没有自然语言标注，训练使用 UMT5 编码区域模板，评测使用空提示词。原生流程从首图生成 4 或 8 个 latent 视角，再渲染其余相机。

## 5. 初步结果

下表来自两张 A100 80 GB 上的[短程验收记录](docs/results/summary.json)。每组统计用 4 条训练序列，验证和测试各取 1 条。3DRAE 两阶段各训练 2 步并提前开启对抗训练，OneWorld 各阶段分别更新 2、1、1、5 次。12 组测试图的预测行与独立推理 PNG 最大像素差均为 0。这只验证两条输出路径一致。样本量和训练步数不足以判断收敛或比较模型优劣。

| 模型与阶段 | MV-8 测试 PSNR (dB) | MV-16 测试 PSNR (dB) |
|---|---:|---:|
| 3DRAE RAE | 13.99 | 23.70 |
| 3DRAE 3DDiT | 11.48 | 6.78 |
| OneWorld RAE | 12.54 | 22.56 |
| OneWorld DiT + CVC | 13.72 | 21.45 |
| OneWorld MDF | 12.84 | 21.00 |
| OneWorld DMD2 | 12.88 | 21.13 |

**3DRAE · MV-8 · 第一阶段**。从上到下为四张参考图、四张目标真值和对应预测。

![3DRAE 多视角重建](docs/results/3drae-mv8-stage1.png)

**OneWorld · MV-8 · 第四阶段**。首行重复展示同一张输入图，第二、三行分别为七个目标相机的真值与预测。

![OneWorld 单图新视角合成](docs/results/oneworld-mv8-stage4.png)

## 6. 代码与回归检查

[统一数据和单卡训练](src/uni3d/multiview/) 与 [原生多卡编排](src/uni3d/official/) 分开维护。原有 [模块契约](src/uni3d/contracts/) 和 [模型适配器](src/uni3d/adapters/) 保留，VGGT-Diff 仅参与原有模块实验。更多断点参数和输出格式见[单卡手册](docs/multiview.md)和[多卡手册](docs/official.md)。

```bash
OMP_NUM_THREADS=2 PYTHONPATH=src "$THREEDRAE_PYTHON" -B -m unittest discover -s tests -p 'test_*.py'
```
