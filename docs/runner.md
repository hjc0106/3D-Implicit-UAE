# Runner 运行手册

三 agent 分工：**manager**（Opus）/ **engineer**（Sonnet）/ **researcher**（Sonnet）。

## 已知故障：Sonnet 档位无法调用工具

**症状**：`claude-sonnet-5-5` 的子 agent 在发出**第一个工具调用**时立即失败：

```
API Error: 400 ... content.N.tool_use.toolset_name: Extra inputs are not permitted
```

**已验证**：
- Opus 子 agent 用同样方式调用工具 → 正常（`echo PROBE_OK` 成功）
- Sonnet 子 agent 连续两次分别在不同任务上失败 → 均在首次 tool_use 处
- 用 `general-purpose` + `model: haiku` 的纯文本探针 → 正常

**结论**：这是当前 endpoint 对 Sonnet 档位工具调用的兼容性问题，不是 prompt 或任务内容的问题。

## 降级策略

| 角色 | 正常配置 | 降级配置 |
|---|---|---|
| manager | Opus | Opus（不受影响） |
| engineer | Sonnet | **Opus**，或由主编排会话直接执行 |
| researcher | Sonnet | **Opus**，或由主编排会话直接执行 |

派发时显式指定 `model: "opus"`。这是用更贵的模型换取可执行性，不是永久方案。

**每次派发前**用一个 1 次工具调用的探针验证目标档位是否恢复，探针失败就直接降级，不要连试三次。

### 关键：改 agent 定义文件里的 `model:` 不生效

三个角色在会话启动时注册并缓存。把 `engineer.md` / `researcher.md` 的
`model: sonnet` 改成 `opus` **不会**改变已缓存的值——省略 `model` 参数派发时
仍会发送 `claude-sonnet-5-5`，继续 400 失败。

**唯一可靠做法**：每次 `Agent` 派发时显式传 `model: "opus"`。

复现记录：2026-12-08 四次复现，其中一次任务仅 `echo ENGINEER_OK` 一条命令，
排除了任务复杂度与 prompt 内容因素；另一次在改完定义文件后仍发送 sonnet。

## 编排循环

```
1. ./scripts/manager.py status             # 看里程碑与待办
2. ./scripts/manager.py next               # 取下一个任务（id / owner / acceptance）
3. 派发 engineer 或 researcher（带 ledger 里的 acceptance 作为验收标准）
4. ./scripts/run.sh gate                   # 硬闸门：形状 + 外部仓库未被改动
5. ./scripts/manager.py done <ID> --result "<N>/N probes"
```

第 4 步不通过则任务不成立，退回第 3 步，并在 ledger 的 `notes` 里写清失败项。

## 闸门的两段

`scripts/run.sh gate` 做两件事，任一失败即整体失败：

1. `tests/verify_shapes.py` 全部探针通过
2. 外部三仓相对 `scripts/repo_baseline.txt` 无**新增**改动

基线在开工时录制（`./scripts/run.sh baseline`）。OneWorld 在 2026-11-26 已有两处本地改动（`infer/infer.py`、`oneworld/rae/gaussian_adapter.py`），早于本项目，已进基线，不应被算作违规。

## 当前状态

- M0 契约层 + harness：**done**（100/100 CPU、123/123 CUDA）
- M1 三仓适配器：**done**（3DRAE 全链路可跑；OneWorld 的 `rae.model` 已可导入——`vggt` 副本在
  `OneWorld/weights/VGGT-source`；VGGT-Diff 通道契约已断言）
- M2 示例 A 结构验证：**done**（T06–T09）。链路、梯度隔离、确定性均成立，
  四类静默失败已由反向探针钉死。**只证明拼接合法，不证明产出可用** ——
  neck 随机初始化，velocity 按构造无意义；可用性见 T13（blocked，缺 2048/p16 权重、
  缺数据集、需算力预算）。
- M3 Objective 三层拆分：**todo**。已定源：`L_structure` 消费解码后的 pointmap，
  不消费 latent 通道切片（证据 `OneWorld/train/train_dit.py:882` 只进 `.detach()` 日志，
  真正的 loss 在 `:886` 对全部 1056 通道取均值）。

### M2 的四个坑（已在计划期实测复现）

1. `OmegaRuntime.forward` 带 `@torch.inference_mode()`（`VGGT-Diff/vggtdiff/omega.py:201`）。
   输出是 inference tensor，直接喂 neck 在 `latent_fuse.py:91` 报
   `RuntimeError: Inference tensors cannot be saved for backward`。**在 `inference_mode` 内 `clone()`
   无效**，必须在外部 `detach().clone()`。
2. `Cameras` 是冻结 dataclass 且没有 `.to()`，device 对齐只能在适配器里做，
   且必须抛 `ValueError` 指名两个 device，而不是漏成 `torch.cat` 的 RuntimeError。
3. `DDTFinalLayer` 零初始化（`3DRAE/src/stage2/models/ddt3d.py:173-175`）：随机初始化下
   velocity 恰为 `0.0`，neck 梯度也恰为 `0.0`。「梯度非 None」在这是空断言。
4. **448×448 + neck p14 会被静默接受**：`448//14=32`，`32*32=1024` 恰好等于 Omega 的 `P`，
   只有射线网格错配。512/p14 报错（1296）、448/p16 报错（784），唯独这一个吻合。
   必须由显式分辨率守卫消灭，不能靠形状检查。
