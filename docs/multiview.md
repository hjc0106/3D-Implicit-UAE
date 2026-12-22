# V3 多视角训练与推理

本仓以单卡、每步一条序列运行原生模型。入口 `scripts/mv.sh` 按模型选择 Python 环境，调用 `python -m uni3d.multiview`。两个环境各自加载原生依赖，原仓库保持只读。无需给外部训练脚本打补丁。

## 数据和环境

默认使用 `$UNI3D_CODES/matrixcity-gs-standard/data/nvs_dataset_v3`。可用 `--root` 指向包含 `subsets/` 与 `images/` 的其他 V3 根目录。六份清单沿用正式划分，训练使用 whu_area1、whu_area5，验证使用 whu_area4，测试使用 whu_area6。未使用 pilot 或旧版的人工留出规则。

| 子集 | 训练 | 验证 | 测试 | Stage 1 参考 + 目标 | Stage 2 参考 + 目标 |
|---|---:|---:|---:|---:|---:|
| MV-8 | 7826 | 1994 | 2359 | 4 + 4 | 1 + 7 |
| MV-16 | 4330 | 982 | 1008 | 8 + 8 | 1 + 15 |

`UNI3D_CODES` 默认是本仓父目录。验证环境是 A100 80 GB，启动前可设置 `CUDA_VISIBLE_DEVICES=0` 选择显卡。脚本默认离线加载下列本地资源。

- 3DRAE 使用 `$UNI3D_CODES/3DRAE/.venv/bin/python`，可用 `THREEDRAE_PYTHON` 覆盖。依赖原仓 `configs/training/dino2_stage{1,2}_scannet.yaml` 和 `checkpoints/{backbones,dino2,perceptual}`。
- OneWorld 使用 `$HOME/miniconda3/envs/oneworld/bin/python`，可用 `ONEWORLD_PYTHON` 覆盖。原仓 `weights/` 下需有 Pi3-source、VGGT-source、Pi3X、OneWorld，Stage 2 还需要 Wan2.1-T2V-1.3B。Stage 1 的 LPIPS 使用 3DRAE 的实现和感知权重。
- 本机验收使用 3DRAE `5ffe54c` 和 OneWorld `ebd6f31` 的现有工作树，包括 OneWorld 中已有的本地修改，见 `scripts/repo_baseline.txt`。缺少编译版 RoPE2D 时 OneWorld 会使用 PyTorch 实现。

## 使用方式

在仓库根目录执行。模型名为 `oneworld` 或 `3drae`，阶段为 `1` 或 `2`，视角数为 `8` 或 `16`。每组训练使用独立输出目录。

```bash
./scripts/mv.sh audit

model=oneworld
views=8
out=runs/demo/$model/mv$views
./scripts/mv.sh "$model" train --views "$views" --stage 1 --steps 100 \
  --val-every 25 --limit 8 --out "$out/rae"
./scripts/mv.sh "$model" train --views "$views" --stage 1 --steps 200 \
  --val-every 25 --checkpoint "$out/rae/last.pt" --out "$out/rae"

./scripts/mv.sh "$model" train --views "$views" --stage 2 --steps 100 \
  --rae "$out/rae/best.pt" --val-every 25 --limit 8 --out "$out/dit"
./scripts/mv.sh "$model" val --views "$views" --stage 2 --limit 8 \
  --checkpoint "$out/dit/best.pt" --out "$out/dit"
./scripts/mv.sh "$model" test --views "$views" --stage 2 \
  --checkpoint "$out/dit/best.pt" --out "$out/dit"
./scripts/mv.sh "$model" infer --views "$views" --stage 2 --split test --index 0 \
  --checkpoint "$out/dit/best.pt" --out "$out/dit"
```

- 不传 `--checkpoint` 时默认加载发布权重。Stage 1 新训练可加 `--scratch`，3DRAE 保留冻结的 DINOv2，OneWorld 保留 Pi3X 和固定特征统计量。Stage 2 默认冻结官方 RAE，`--rae` 可改用同模型、同视角数的 Stage 1 微调断点。沿用发布版 latent 统计量，未针对新 RAE 重新估计。请保留该文件，Stage 2 恢复会校验其 SHA-256，移动后可用 `--rae` 重新指定。
- `--steps` 是累计步数。每轮由 seed 和 epoch 生成随机排列，恢复时跳过已完成位置。默认 seed 为 42。断点保存可训练参数、持久缓冲区、AdamW 状态、步数、配置与历史最佳 PSNR。冻结权重从原始发布文件重载。训练时校验训练清单摘要，启用验证后也校验验证清单。恢复时需再次指定验证周期。
- 默认每 100 步和最后一步原子替换 `last.pt`。传入 `--val-every` 后在周期和最后一步验证，按平均逐帧 PSNR 保存 `best.pt`。训练中的 `--limit` 只限制验证序列数。建议先用小范围调试。独立 val/test 默认遍历整个划分，infer 默认只处理一条。评测按 `--index` 和 `--limit` 取连续序列。
- `config.json` 和 `train.jsonl` 记录配置、样本、损失和裁剪前梯度范数。`val_N/`、`test_N/` 保存逐帧 PSNR 和首条序列的参考、真值、预测三行图。`infer_test_N/` 保存每条序列的预测拼图及相机顺序。重复评测同一输出目录、划分和步数会覆盖同名报告。

## 代码分工与算法范围

`src/uni3d/multiview/data.py` 按字节偏移读取清单，按像素中心变换内参，保留双精度 c2w。Stage 1 沿用清单顺序，Stage 2 按 frame 排序，3DRAE 仍用排序前的参考相机确定坐标系。infer 只打开参考图像。val/test 单独保留真值，模型入口只收到参考 RGB 和相机。

`engine.py` 定义 Backend 接口，管理采样、AdamW、梯度裁剪、断点和评测。四个后端通过 `uni3d.paths` 导入真实模型。已有 `uni3d.adapters` 继续负责模块拼接和形状契约。此处训练完整原生网络或指定模块，不需要随机拼接层。

| 后端 | 输入尺寸 H×W | 训练对象与目标 | 默认学习率 |
|---|---|---|---:|
| 3DRAE Stage 1 | 224×224 | neck 与 RGB decoder，L1 + LPIPS | 1e-6 |
| OneWorld Stage 1 | 448×448 | 原生 configure_trainable 参数组，目标渲染、参考渲染及直接重建 MSE，KL 和 LPIPS | 5e-6 |
| 3DRAE Stage 2 | 224×224 | 全量 3DDiT，原生 transport 损失，10 步 ODE 采样 | 1e-6 |
| OneWorld Stage 2 | 224×448 | 微调输出头相关模块，x0 损失 + 0.2 × CVC，四步采样 | 2e-6 |

统一循环使用固定学习率，可由 `--lr` 指定。Stage 1 的 LPIPS 默认从第 0 步（3DRAE）或完成 20 步后（OneWorld）开始，可用 `--lpips-start` 调整。未复现官方多卡调度、Muon、EMA、后期对抗训练或 OneWorld MDF 与蒸馏训练。

OneWorld Stage 2 将 448 方图中心裁剪至 224×448，同步调整主点。发布权重只含 8 个视角位置。MV-16 沿视角轴对两张冻结位置嵌入表做线性插值并保留端点，属于实验性扩展。两种模型的分辨率、视场及阶段目标不同，抽样 PSNR 不适合直接排名。

## 回归验收

```bash
PYTHONPATH=src ../3DRAE/.venv/bin/python -B -m unittest discover -s tests -p 'test_mv*.py'
./scripts/verify_mv.sh 3drae 1 8 runs/new-check
# 如需完整矩阵，请使用一个新的空目录
for m in 3drae oneworld; do
  for s in 1 2; do
    for v in 8 16; do
      ./scripts/verify_mv.sh "$m" "$s" "$v" runs/matrix
    done
  done
done
../3DRAE/.venv/bin/python -B scripts/check_mv.py runs/matrix
```

每组分进程执行一步训练、恢复到第二步、验证一条、测试一条、无目标 RGB 推理一条。检查训练日志与指标，并比较测试图预测行和独立推理 PNG。八组 last.pt 合计约 36 GiB，运行时需另留临时写入空间。此验收覆盖执行流程，收敛与泛化需用更长训练和全量评测确定。
