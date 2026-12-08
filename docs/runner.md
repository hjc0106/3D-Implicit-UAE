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

- M0 契约层 + harness：**done**（50/50 探针）
- M1 三仓适配器：**done**（3DRAE 全链路可跑；OneWorld 缺 `third_party/vggt` 无法 import `rae.model`；VGGT-Diff 通道契约已断言）
- M2 Omega→3DDiT 真实权重链路：**blocked**，缺 checkpoint，且 Omega 走 PIL 不可反传
- M3 Objective 三层拆分：**todo**
