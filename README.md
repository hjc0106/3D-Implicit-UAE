# 3D-Implicit-Unified

统一 3D 隐式表征模型架构：把 **3DRAE / OneWorld / VGGT-Diff** 拆成可互换模块并重组。

三个外部仓库保持只读（`/home/hongjiacheng/codes/{3DRAE,OneWorld,VGGT-Diff}`），本仓只包含契约、适配器与编排。

## 快速开始

```bash
./scripts/run.sh gate          # 验收闸门：形状验证 + 外部仓库未改动
./scripts/manager.py status    # 里程碑与任务台账
./scripts/manager.py next      # 下一个可执行任务
```

## 项目结构

```
src/uni3d/
  contracts/     # 不可轻易改动的共享表面
    bundles.py   # FeatureBundle / LatentBundle / CondBundle / DecodedScene + Axes
    cameras.py   # CameraFrame 与 canonicalize_reference_relative
    interfaces.py# GeometryEncoder / LatentCompressor / Denoiser / Renderer / Objective
  adapters/      # 三仓薄适配层，import 真实模块，不重新实现
    threedrae.py oneworld.py vggtdiff.py
tests/
  verify_shapes.py  # 50 条探针，随机张量，无需权重
.claude/agents/     # manager / engineer / researcher 角色定义
scripts/            # run.sh（闸门） manager.py（台账）
docs/runner.md      # 运行手册、降级策略、已知故障
tasks/ledger.json   # 任务台账
```

## 四条契约轴

splice 是否合法由 `Axes` 判定，任一不匹配即 `ValueError`：

| 轴 | 取值 | 意义 |
|---|---|---|
| `layout` | `TOKEN_SET` / `GRID` / `GRID_CHANNEL_COND` | latent 是否有网格 |
| `patch_stride` | 14 / 16 | 与编码器 stride 成对 |
| `varlen` | 只有 3DRAE 定长 1024 为 False | `pos_embed` 是学习参数 |
| `param` | `VELOCITY` / `X0` | 接错是静默梯度错误 |

第五轴 `CameraFrame`：OneWorld latent 只在 `REFERENCE_RELATIVE_MAXABS` 下有效。

## 当前状态

- **M0** 契约 + harness：done（100/100 CPU、123/123 CUDA）
- **M1** 三仓适配器：done（OneWorld 的 `rae.model` 已可导入——`vggt` 的字节相同副本在 `OneWorld/weights/VGGT-source`，已接入 `paths.EXTERNAL_PKGS`）
- **M2** 示例 A 结构验证：**done**。Omega → LatentFuseNeck(2048→768, p16) → 3DDiT 全链路 forward/反向/确定性成立。**只证明拼接合法，不证明产出可用**：neck 为随机初始化，velocity 按构造无意义（见 T13）
- **M3** Objective 三层拆分：todo

详见 `docs/runner.md`，任务状态以 `tasks/ledger.json` 为准。
