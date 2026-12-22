# 在 V3 上运行原生多卡训练

保留 [单卡微调入口](multiview.md)。`scripts/official.sh` 单独启动原仓的训练脚本，使用独立实验目录，原生断点与 `scripts/mv.sh` 的 last.pt 不通用。原仓路径、模型环境与 V3 根目录沿用单卡入口的约定。所有阶段都能用 `--root` 指定解压后的数据目录。一个实验目录只对应一种模型、一个视角数、一份训练清单和一个种子。

### 3DRAE

下例每个进程处理一条序列，使用两张卡。将 8 改为 16 并换新目录即可切换子集。正式训练不传 `--steps` 时采用原仓 YAML 的步数，默认开启官方可视化。下面用小步数演示续训与导出，统计量默认遍历整个训练集。

```bash
export CUDA_VISIBLE_DEVICES=0,1
out=runs/native/3drae/mv8
args=(--out "$out" --views 8)
./scripts/official.sh 3drae train "${args[@]}" --gpus 2 --stage 1 --steps 100 --pretrained
./scripts/official.sh 3drae train "${args[@]}" --gpus 2 --stage 1 --steps 200 \
    --resume "$out/stage1/checkpoints/step-00000100.pt"
./scripts/official.sh 3drae stats "${args[@]}" --gpus 2
./scripts/official.sh 3drae train "${args[@]}" --gpus 2 --stage 2 --steps 100 --pretrained
./scripts/official.sh 3drae test "${args[@]}" --stage 1 --limit 2
./scripts/official.sh 3drae infer "${args[@]}" --stage 2 --split test --index 0
```

- Stage 1 沿用清单前后半组，使用 DINOv2、Muon/AdamW、LPIPS、EMA、学习率预热及余弦调度。默认第 50,000 步启动判别器，第 60,000 步加入生成器对抗损失。可用 `--disc-start` 和 `--gan-start` 调试。传 `--pretrained` 读取官方 neck 及 RGB decoder，否则按原仓初始化。
- 训练结束自动导出 EMA 到 stage1/neck.safetensors 和 decoder.safetensors。stats 按 rank 分片，不补齐重复样本，以双精度跨卡累加每个 latent 位置的和、平方和及计数。使用全部视图编码，与 Stage 2 目标一致。统计阶段的 `--steps` 限制每个 rank 的批次数，仅用于快速测试。统计文件已存在时拒绝覆盖。
- Stage 2 加载上述权重与 stats.safetensors，按 frame 排序，单图条件、全部相机，训练全量 3DDiT。沿用原仓 AdamW、线性调度、EMA、transport 目标和 DDP。传 `--pretrained` 加载发布的 3DDiT。结束后导出 stage2/3ddit.safetensors。独立 val/test/infer 使用导出的权重和 10 步 ODE。
- `--steps` 是累计训练步数。`--save-every`、`--vis-every` 控制保存与可视化间隔。设 `--vis-every 0` 可关闭可视化。原生断点保留模型、EMA、优化器、调度器及 Stage 1 判别器状态。按已完成的全局步数恢复数据顺序，原生脚本未保存完整随机数状态，不保证逐位复现。
- 只需重新导出时使用 `./scripts/official.sh 3drae export --stage 1 --views 8 --out "$out" --checkpoint "$out/stage1/checkpoints/step-00000200.pt"`。切换表征后，应使用新的实验目录重算统计并重新训练下游。
- 每次训练按全局批次丢弃末尾不足一批的样本，统计则保留。轻量包每个视角只有两条训练序列，可用两卡。默认 torchrun 单机，使用本机可见设备的前 N 张卡。该工作机测试时使用 `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` 绕开默认通信路径阻塞。其他机器可先用默认 NCCL 配置。

### 3DRAE 双卡验收

```bash
./scripts/verify_official.sh 3drae 8 runs/check/rae8
./scripts/verify_official.sh 3drae 16 runs/check/rae16
../3DRAE/.venv/bin/python -B scripts/check_official.py runs/check/rae8 runs/check/rae16
```

验收提前开启 GAN，两阶段均在第一步保存、重启后续训至第二步，随后检查原生优化器、EMA 更新、统计量、评测输出及无目标 RGB 推理。每组保留两份完整阶段断点，建议预留 40 GiB 以上。

### OneWorld

需要 GNU patch、原仓 `train/` 脚本、Wan2.1-T2V-1.3B（含本地 UMT5-XXL 编码器与 tokenizer）、Pi3X、OneWorld 发布包，以及 3DRAE 的 VGG/LPIPS 文件。轻量数据包不包含这些模型。Stage 1 接入原生 train_rae.main，后面三阶段对原生 train_dit.py 和 train_distill.py 应用仓内差异文件，读取修订后的代码到内存执行。原仓保持只读。补丁依赖本机版本，应用失败时需核对上游改动。

```bash
export CUDA_VISIBLE_DEVICES=0,1
out=runs/native/oneworld/mv8
args=(--out "$out" --views 8 --gpus 2)
./scripts/official.sh oneworld train "${args[@]}" --stage 1 --steps 100 --pretrained
./scripts/official.sh oneworld stats "${args[@]}"
./scripts/official.sh oneworld train "${args[@]}" --stage 2 --steps 100 --pretrained
./scripts/official.sh oneworld train "${args[@]}" --stage 3 --steps 120
./scripts/official.sh oneworld train "${args[@]}" --stage 4 --steps 20
./scripts/official.sh oneworld verify "${args[@]}" --stage 4 --limit 1
```

| 阶段 | 默认步数 | 运行方式与产物 |
|---|---:|---|
| 1 RAE | 20,000 | DDP，原生四分辨率，重建、渲染、KL，500 步后启用 LPIPS。最终权重 stage1/final.pt |
| stats | 整个 train | 双精度聚合参考与上下文的 1056 通道均值和标准差，输出 stage1/stats.pt |
| 2 DiT + CVC | 100,000 | 全量 Wan DiT 与 EMA 使用 FSDP FULL_SHARD，文本投影使用 DDP。保留原生扩散与 CVC 损失 |
| 3 MDF | 累计 120,000 | 读取 Stage 2 最新分片并联合更新生成器与 FSDP 三维解码器，使用像素和 LPIPS 损失 |
| 4 DMD2 | 20,000 次更新 | 恢复 MDF 教师、学生和 fake score 模型。每 5 次更新含 1 次生成器更新、4 次 fake score 更新 |

- Stage 1 默认加载 Pi3X，使用发布包的反归一化系数。Stage 2 默认从 Wan 主干初始化，使用发布包中提取的输入投影。`--pretrained` 分别从已发布 RAE 和生成器热启。Stage 1 启用可训练的后验，Stage 2 对 MV-8 取前四个视角位置嵌入。可用 `--input-align PATH` 替换输入投影。
- 沿用 V3 原始清单的前后半组。MV-16 与原生 8 个上下文视角和 8 个留出视角一致。MV-8 改为 4+4。Stage 2 至 4 采用 224×448 中心裁剪，在上下文视角上学习生成，第一张图为条件。留出相机供蒸馏的新视角反馈使用。推理从一张参考图生成 4 或 8 个 latent 视角，解码高斯后渲染其余 7 或 15 个相机。psnr 覆盖全部非首图，heldout_psnr 只统计留出组。旧单卡入口的时间排序与位置插值策略保持不变。
- V3 缺少自然语言标注，默认通过本地 UMT5 在 CPU 上编码区域名短、长模板和空提示词。文本库及模板保存在 assets/。这只验证文本通路，无法替代真实图像描述。可传 `--text-store PATH` 使用原生 WanTextEmbeddingStore 格式的自有文本库，键为 scene_tile_object。独立评测使用空提示词。
- 每卡一条序列，Stage 2/3 需要偶数卡以满足长短文本 1:1。Stage 3 的 `--steps` 是从 Stage 2 起累计，必须大于上游步数。Stage 4 的 `--steps` 是独立更新数，必须是 5 的倍数。原仓蒸馏写死的 16 卡和 120,000 来源步已改为读取实际 MDF 断点并校验进程数。
- Stage 1 用 `--resume "$out/stage1/final.pt"` 恢复。后续阶段的 latest.txt 指向 checkpoints/slot*，可传 `--resume "$out/stage2/checkpoints/slot0"` 等相应目录。原生分片按卡编号保存，恢复和评测均需与训练相同的卡数。Stage 2 至 4 沿用官方的权重恢复语义，**优化器状态会重置**。更换数据或基座时请创建新目录。
- `verify` 依次执行 val、test、infer，默认每项一条，复用同一组权重。单独执行 val、test 时默认全量，infer 默认一条。阶段 2、3 评测对非蒸馏权重采用四步采样作流程检查，阶段 4 读取学生的实际采样时间表。
- 双卡快速验收用 `./scripts/verify_official.sh oneworld 8 runs/check/ow8`。换 16 和新的输出目录即可覆盖 MV-16。每组建议至少预留 80 GiB 磁盘，长训还需考虑检查点轮换。可用 `UNI3D_GPU_FRACTION` 为每个 torchrun 进程配置 PyTorch 显存分配比例上限。
