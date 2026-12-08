# 3D-Implicit-Unified

统一 3D 隐式表征：把 **3DRAE** / **OneWorld** / **VGGT-Diff** 拆成可互换模块并重组。

三仓只读（`/home/hongjiacheng/codes/{3DRAE,OneWorld,VGGT-Diff}`），本仓只做适配与编排。

## 一、核心抽象

一句话：三个工作都在做「**给定部分观测（reference latent + 相机），去噪出其余 latent**」。差异只在 bundle 的**布局**：

| | latent 粒度 | 网格 | 通道 | 随 V 变 |
|---|---|---|---|---|
| 3DRAE | token 级压缩（V×P → 固定 1024） | 无 | 768 | 否 |
| OneWorld | 通道级压缩，网格保留 | H/14 | 1056 = 1024+32 | 是 |
| VGGT-Diff | 不压缩，条件塞进通道 | H/16 | 452 入 / 16 出 | 是 |

## 二、四条契约轴（splice 合法性）

| 轴 | 取值 | 谁卡住 |
|---|---|---|
| `layout` | `TOKEN_SET` / `GRID` / `GRID_CHANNEL_COND` | 网格化解码头无法接 token set |
| `patch_stride` | 14 / 16（+ 8 给 Plücker unshuffle） | 必须与编码器 stride 成对选取 |
| `varlen` | 仅 3DRAE 定长 1024 为 `False` | `pos_embed` 是学习参数，不能插值 |
| `param` | `VELOCITY`（3DRAE、VGGT）/ `X0`（OneWorld） | 接错是静默梯度错误 |

第五轴：`CameraFrame`。OneWorld latent 只在 `REFERENCE_RELATIVE_MAXABS` 下有效。

## 三、五接口

`GeometryEncoder` → `LatentCompressor` → `Denoiser` → `Renderer`，外加 `Objective`
（拆三层：`L_latent` / `L_structure` / `L_appearance`）。

## 四、验收

```bash
PYTHONPATH=/home/hongjiacheng/codes/3DRAE/src:/home/hongjiacheng/codes/VGGT-Diff:$PWD/src \
/home/hongjiacheng/codes/3DRAE/.venv/bin/python tests/verify_shapes.py
```

必须全绿。新增模块要有**正向探针 + 反向探针**（后者断言某个错法必须报错）。

## 五、三 agent

- **manager**（Opus）—— 定任务、跑验收闸门、维护 `tasks/ledger.json`
- **engineer**（Sonnet）—— 写适配器与探针，外部仓库只读
- **researcher**（Sonnet）—— 带 `file:line` 证据回答契约问题，不写代码

## 六、踩过的坑（勿重犯）

1. `LatentFuseNeck` **自己**在 ray_maps 后拼 1 通道可见性 mask，调用方给 6 通道 `[B,V,H,W,6]`。
2. neck 的 `pose_img_embed` patch 尺寸必须等于编码器 stride，否则 `dino+pose` 张量尺寸不匹配。
3. `OmegaGridAdapter` 名为 adapter 实为 renderer：输入 `[B,V,P,C]`，输出 `[B,C,1+F,h,w]`，需 `output_hw` 与 `num_output_frames`。
4. `Pi3X` 用 `from_pretrained`，不是自定义 builder。
5. 3DDiT 的 `time_dist_shift_dim` = `latent_tokens × in_channels`，必须推导而非写死。
6. Omega 走 `list[PIL.Image]`，**不可反传**；它的 pointmap 只能当监督信号。
