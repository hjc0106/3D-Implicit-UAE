# V4 多视角微调

V4 延续 512 × 512 RGB、像素内参、OpenCV 位姿和米制平移。清单前半组为参考，后半组为目标。单卡第二阶段保持原有 frame 排序，使用一张条件图生成其余视角。模型结构、损失和相机变换无需修改。

| 清单目录 | train | val | test | 来源 |
|---|---:|---:|---:|---|
| subsets/mv8 | 7992 | 2005 | 2372 | WHU-OMVS、MatrixCity、Rubble、SciArt |
| subsets/mv16 | 4347 | 982 | 1008 | WHU-OMVS，训练另含 17 条 SciArt |

每个目录下有 train.jsonl、val.jsonl、test.jsonl。views 中的 image 相对数据集根目录，复制数据时请保留 mv16/images 指向 ../mv8/images 的相对软链接。source 存放原始数据，subsets/3dgs/index.jsonl 可按 gs_key 关联三维资产。当前微调只使用清单、裁剪 RGB 和相机，无需解压原图或读取 PLY、PRF。

## 从第一阶段微调到第二阶段推理

先按 [README](../README.md) 安装环境及权重。启动脚本默认仍指向 V3，使用 --root 或下方验收脚本的第五个参数选择 V4。不同版本请用独立输出目录，防止混用清单和断点。

```bash
set -e
export CUDA_VISIBLE_DEVICES=0
DATA=/datacc05/hongjiacheng/3dgs-scene-data/nvs_dataset_v4
OUT=runs/v4-demo
./scripts/mv.sh audit --root "$DATA"
for model in 3drae oneworld; do
  for v in 8 16; do
    ./scripts/verify_mv.sh "$model" 1 "$v" "$OUT" "$DATA"
    seed=1199
    if [[ $v == 16 ]]; then seed=333; fi
    MV_SEED="$seed" MV_RAE="$OUT/$model/stage1/mv$v/last.pt" \
      ./scripts/verify_mv.sh "$model" 2 "$v" "$OUT" "$DATA"
  done
done
../3DRAE/.venv/bin/python -B scripts/check_mv.py "$OUT" > "$OUT/summary.json"
```

每阶段训练一步后重启续训到第二步，再各取一条验证、测试和独立推理。等第一阶段命令退出后再加载 last.pt，训练日志在断点落盘前写入。第二阶段使用特定种子让首步分别覆盖 MatrixCity 和 SciArt。测试首条分别来自 Rubble 与 WHU，不能据此横向比较两种视角数。验收检查有限损失、非零梯度、帧数、相机顺序和两条预测路径的一致性。

单独复用已微调的第二阶段断点，以 OneWorld MV-8 为例。保留第一阶段断点，移动后用 --rae 指定新路径。

```bash
out="$OUT/oneworld/stage2/mv8"
./scripts/mv.sh oneworld infer --root "$DATA" --views 8 --stage 2 \
  --out "$out" --checkpoint "$out/last.pt" --split test --index 0
```

更多训练参数见[单卡手册](multiview.md)。[原生多卡入口](official.md)同样接受 --root，已适配清单摘要、统计和文本库。多卡验收命令见下节。

## 官方多卡短程验收

下例在同一对 GPU 上依次检查两个模型、两种视角数。先准备上文的环境、权重和 DATA，选择空输出目录。两种模型均使用原生训练脚本，OneWorld 通过仓内补丁适配 V4。脚本最后检查实际训练清单的 SHA-256、验证和测试样本、相机顺序以及独立推理图。四组完整产物建议预留 250 GiB 以上磁盘。

```bash
set -e
export CUDA_VISIBLE_DEVICES=0,1
DATA=/datacc05/hongjiacheng/3dgs-scene-data/nvs_dataset_v4
OUT=runs/v4-native-demo
for v in 8 16; do
  ./scripts/verify_official.sh 3drae "$v" "$OUT/rae$v" "$DATA" 2
done
for v in 8 16; do
  ./scripts/verify_official.sh oneworld "$v" "$OUT/ow$v" "$DATA" 2
done
OMP_NUM_THREADS=2 ../3DRAE/.venv/bin/python -B scripts/check_official.py \
  --root "$DATA" "$OUT/rae8" "$OUT/rae16" "$OUT/ow8" "$OUT/ow16" > "$OUT/summary.json"
```

- 3DRAE 两阶段各训练一步，保存后续训至第二步。第一阶段提前开启对抗损失，导出 EMA，再统计 latent，第二阶段训练 3DDiT。检查两个断点间模型与 EMA 的变化、优化器、调度器及判别器状态。
- OneWorld 的 RAE 从第一步恢复到第二步。DiT + CVC 训练一步，MDF 继承分片并训练至累计第二步。DMD2 加载 MDF 教师并完成一个五次更新周期。分片权重需保持相同进程数进行恢复和评测。前两阶段之间的统计在双卡上各取两条训练序列。
- 每阶段 val、test、infer 各处理一条序列。MV-8 测试首条来自 Rubble，MV-16 来自 WHU。指标用于核查数据和权重传递。正式训练按[原生多卡手册](official.md)去掉短跑步数限制，重新计算完整训练集统计。
- 验收机为 A100 80 GB，使用 NCCL_P2P_DISABLE=1 和 NCCL_IB_DISABLE=1。OneWorld 蒸馏的 PyTorch 峰值超过每卡 32 GiB，还需为通信、缓存和其他进程留出空间。显存不足时，可换一对卡，使用原输出目录和相同进程数重试未写出断点的阶段。已写出完整断点时使用手册中的 --resume，避免重复执行已有统计的第一阶段。

### 双卡实测结果

[验收记录](results/v4-official.json)包含四组实验的训练清单摘要、卡数、统计样本数、验证和测试 PSNR 及最大像素差。每组统计 4 条，验证和测试各 1 条。12 个阶段的测试预测与独立推理均逐像素一致。OneWorld 第二至第四阶段评测启用 PyTorch 确定性算法，避免多轮反馈放大细小数值差异。以下数值只用于短跑复核，无法代表完整测试集性能。

| 测试 PSNR（dB） | MV-8 | MV-16 |
|---|---:|---:|
| 3DRAE RAE | 18.37 | 23.70 |
| 3DRAE 3DDiT | 11.78 | 12.08 |
| OneWorld RAE | 11.61 | 22.56 |
| OneWorld DiT + CVC | 9.87 | 21.73 |
| OneWorld MDF | 12.88 | 16.48 |
| OneWorld DMD2 | 12.76 | 16.60 |
