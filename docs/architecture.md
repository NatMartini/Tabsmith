# Architecture

[中文](#中文)

## Stages and records

```mermaid
flowchart TD
    C[tabsmith CLI] --> W[tabsmith-workflow]
    S[Rust SDK: Workspace] --> W
    W --> P[ProjectConfig: defaults < tabsmith.toml < profile < --set]
    P --> D[DataSnapshot: content hash + copy]
    D --> R[Column roles + target check]
    R --> SP[SplitManifest: stratified / group]
    SP --> F[FittedTransform: train rows only]
    F --> T[Training: Burn 0.22 Flex CPU / Vulkan / CUDA, Tabsmith GBDT]
    T --> RUN[Run: history, checkpoints, metrics, receipt]
    RUN --> E[EvaluationRecord + test ledger]
    E --> B[InferenceBundle]
    B --> RT[tabsmith-runtime Predictor]
    RT --> A[Your Rust application]
    RT --> WASM[WebAssembly: examples/wasm-predict]
    RUN --> REP[Static HTML/JSON report]
```

Every arrow crosses a contract defined in `tabsmith-contracts` with an explicit
format version. Stages are content-addressed so unchanged inputs are reused (R1)
and changed inputs invalidate exactly the dependent stages:

| Stage | Identity (hash of) | Stored at |
|---|---|---|
| Snapshot `s-…` | file SHA-256, read options, snapshot mode, id column | `.tabsmith/snapshots/<id>/` (copy of the file + `snapshot.json`) |
| Split `sp-…` | snapshot, strategy, seed, fractions, target, positive label, group column, algorithm version | `.tabsmith/splits/<id>.json` (one digit per row) |
| Transform `t-…` | split, preprocessing config, column roles, transform version, threshold | `.tabsmith/transforms/<id>/fitted.json` |
| Run `run-NNN` | sequential; records all of the above + config hash | `.tabsmith/runs/<id>/` |
| Bundle `b-…` | SHA-256 of all bundle files | `bundles/<run-id>/` |

## One preprocessing implementation

`tabsmith_runtime::transform::apply_transform` is the only code that turns raw
values into model inputs. Training (`Workspace::split_data`), evaluation, offline
CSV prediction (`tabsmith predict`) and application prediction (`Predictor`) all
call it with the frozen `FittedTransform`. Fitting (`tabsmith_workflow::fit`)
uses the runtime's coercion functions (`coerce_numeric`, `coerce_category`) so
the value semantics are shared too.

Raw values are typed (`Null`, `Bool`, `Int`, `Float`, `Text`) and coercion is
strict: a number sent as text is an error, integral floats and integers map to
the same category, `NaN` is a missing value by default (`preprocess.nan`), ±inf
is rejected.

## Tasks

The recipe fixes the task: `tabular-binary@0.1`, `tabular-multiclass@0.1` or
`tabular-regression@0.1`. Every task-dependent value is an enum whose variants carry
exactly that task's data: targets (`Targets`), metrics (`Metrics`, tagged by `task` in
JSON), and the runtime's prediction outcome (`Outcome`, flattened into `Prediction`).
Regression targets are learned standardised; the scale is part of the output schema, so
predictions come back in the target's units.

## Training engines and runtime

The networks (`linear`, `small-mlp`) train with Burn 0.22 on the Flex CPU backend
(single thread), or on a GPU (below). Tabsmith initialises weights from its own
versioned PRNG, uses a minibatch order that is a pure function of `(seed, epoch)` and has
no stochastic layers, so a checkpoint (model record + Adam state + loop state + best
weights) is enough for an exact resume. Validation after each epoch runs the runtime on
all cores, rows split between threads; every row is computed exactly as on one thread.

`gbdt` is Tabsmith's own histogram gradient boosting (`tabsmith-workflow/src/gbdt/`),
trained on the same fitted features. One boosting round is one epoch of the same
training state, so checkpoints, cancellation and exact resume work alike. It runs on
up to 12 threads (`RAYON_NUM_THREADS` overrides that), on workers that spin between sections
(`pool.rs`). Its histograms are sums of integers, which have no order, so the result does not
depend on the thread count ([D15](design-decisions.md#d15-the-trees-add-integers-on-workers-that-spin)),
and leaf values are rounded to f32 before they update the scores, so the runtime reproduces
the trainer exactly.

The runtime executes the engine-neutral model (`model.config.json`: dense layers, or a
`tabsmith.trees.v1` tree ensemble) with its own small FP32 kernels. Each run records
the max output difference between the engine and the runtime on validation rows
("engine Δ", ~1e-7 for networks, 0 for trees).

The runtime crate does not depend on Burn or Polars. `examples/predict-app` is a
standalone Cargo project whose dependency tree proves it, and `examples/wasm-predict`
compiles the unchanged runtime to WebAssembly. A batch of 4,096 rows or more runs on up to
16 plain scoped threads, with the same predictions in the same order at any thread count.

The kernels live in `tabsmith-embedded`, a `no_std` crate without allocation or
dependencies, whose kernels are all `const fn`s. `tabsmith-macros` uses them too: `model!(name, "path")` verifies a
bundle with the runtime while the application compiles, and generates a module with the
model's input contract as types, the weights as constants, each tree as a function of nested
`if`s, and a `predict` with the same arithmetic. A compiled model therefore predicts exactly
what the runtime predicts, and `exp`, libm's algorithm written in the kernel crate, makes both
the same on every platform and in the compiler (D17; `tests/equivalence.rs`,
`tests/portable.rs`, `tests/tree_code.rs` and `tests/const_eval.rs` in `tabsmith-macros`).
An application depends on one crate, `tabsmith`, which re-exports the kernels as
`tabsmith::embedded` and offers the macro as `tabsmith::model!`, whose code reaches the
kernels there; its `runtime` feature adds `tabsmith::runtime`. `examples/embedded-predict`
builds three compiled models, one of them imported from XGBoost through `tabsmith::model!`,
for a Cortex-M4F microcontroller (D14).

Rules over regions of inputs go through `tabsmith_runtime::audit` (D18): `tabsmith audit`,
`Predictor::audit` and `model!(…, rule(…))` parse the same text, search boxes of features with
the kernels' bounds, confirm every counterexample with `predict_one`, and check every proof
again with the `const fn` walk of `tabsmith_embedded::rules`, which a compiled model also hands
to the compiler.

Models trained by XGBoost and LightGBM enter through `tabsmith_workflow::import` (D19):
`tabsmith import` reads XGBoost's JSON or LightGBM's text, renumbers each tree in preorder,
puts the trees in the runtime's order and writes a bundle like any other, with an identity
transform, status `imported` and the closeness to the library in its notes. An XGBoost model
says `"sum": "f32"`, and every walk of it adds its leaves as XGBoost does, so its margins come
out bit for bit; a field whose splits send a missing value both ways refuses one. Nothing in the
runtime, the macros or the kernels depends on where a bundle came from.

## Devices

`DevicePlan` is computed before training: requested device, compiled backends, detected
hardware (read-only), selected backend, precision, certification, data placement, copy
path, memory estimate. After training a `DeviceReceipt` records what actually ran and
whether it matched the plan. Nothing falls back silently: a device that is not compiled
in, not present, or not able to train at the requested precision is an error.

GPU training is compiled in with the Cargo features `vulkan` and `cuda` (`gpu` on the
CLI). It runs Burn's CubeCL backends with kernel fusion and without autotuning, because
autotuning picks kernels by timing and two processes could train different weights.
CUDA on compute capability 8.0+ computes f32 matrix products in TF32 and therefore needs
`execution.precision = "tf32"`; Vulkan computes fp32. `auto-certified` uses a GPU only
if it is listed in `certified_devices.json` (written from the evidence of
`tools/gpu_certify.py`, in `reports/gpu/`) and the cost model expects it to be at least
twice as fast as the CPU. `gbdt` always trains on the CPU. The reasons behind these rules
are in [design-decisions.md](design-decisions.md) (D5, D11).

---

## 中文

### 阶段与记录

上图中每个箭头都跨越 `tabsmith-contracts` 中定义、带显式格式版本的契约。各阶段按内容寻址：输入不变时复用（R1），输入变化时只让依赖它的阶段失效。

| 阶段 | 身份（对以下内容求哈希） | 存放位置 |
|---|---|---|
| 快照 `s-…` | 文件 SHA-256、读取选项、快照模式、id 列 | `.tabsmith/snapshots/<id>/`（文件副本 + `snapshot.json`） |
| 切分 `sp-…` | 快照、策略、种子、比例、目标列、正类、分组列、算法版本 | `.tabsmith/splits/<id>.json`（每行一个数字） |
| 变换 `t-…` | 切分、预处理配置、列角色、变换版本、阈值 | `.tabsmith/transforms/<id>/fitted.json` |
| Run `run-NNN` | 顺序编号；记录以上全部及配置哈希 | `.tabsmith/runs/<id>/` |
| Bundle `b-…` | 包内全部文件的 SHA-256 | `bundles/<run-id>/` |

### 只有一份预处理实现

`tabsmith_runtime::transform::apply_transform` 是把原始值变成模型输入的唯一代码。训练、评估、离线 CSV 预测（`tabsmith predict`）和应用内预测（`Predictor`）都用冻结的 `FittedTransform` 调用它。拟合阶段也使用运行时的类型转换函数，因此值语义同样共享。

原始值带类型（`Null`、`Bool`、`Int`、`Float`、`Text`），转换是严格的：用文本发送数字会报错；整数和整数值浮点数映射到同一类别；`NaN` 默认视为缺失（`preprocess.nan`）；±inf 被拒绝。

### 任务

recipe 决定任务：`tabular-binary@0.1`、`tabular-multiclass@0.1` 或 `tabular-regression@0.1`。所有与任务相关的值都是枚举，每个变体只携带该任务的数据：目标（`Targets`）、指标（`Metrics`，JSON 中以 `task` 标记）、运行时的预测结果（`Outcome`，展平进 `Prediction`）。回归目标以标准化形式学习，尺度写在输出 schema 中，因此预测值使用目标列本身的单位。

### 训练引擎与运行时

神经网络（`linear`、`small-mlp`）使用 Burn 0.22 的 Flex CPU 后端（单线程）训练，也可以在 GPU 上训练（见下）。Tabsmith 用自带的、有版本的伪随机数生成器初始化权重；小批次顺序只取决于 `(seed, epoch)`；没有随机层。因此检查点（模型记录 + Adam 状态 + 循环状态 + 最佳权重）足以精确续训。每个 epoch 之后的验证在所有核心上运行运行时，按行分给各线程；每一行的计算与单线程完全相同。

`gbdt` 是 Tabsmith 自己实现的直方图梯度提升树（`tabsmith-workflow/src/gbdt/`），使用同样的拟合特征。一轮提升就是同一训练状态中的一个 epoch，因此检查点、取消和精确续训的机制完全相同。它最多用 12 个线程（可用 `RAYON_NUM_THREADS` 覆盖），工作线程在并行段之间自旋等待（`pool.rs`）。直方图是整数和，没有顺序，所以结果与线程数无关；叶子值在更新得分前先舍入到 f32，所以运行时能精确复现训练端的输出。

运行时用自己的小型 FP32 内核执行与引擎无关的模型（`model.config.json`：全连接层，或 `tabsmith.trees.v1` 树集成）；每个 Run 记录引擎与运行时在验证集上输出的最大差异（“engine Δ”，网络约 1e-7，树为 0）。

运行时 crate 不依赖 Burn 或 Polars。`examples/predict-app` 是独立的 Cargo 项目，其依赖树可以证明这一点；`examples/wasm-predict` 把未经修改的运行时编译成 WebAssembly。4,096 行以上的批量最多用 16 个普通的 scoped 线程，线程数不影响预测和顺序。

这些内核放在 `tabsmith-embedded` 中：一个不分配内存、没有任何依赖的 `no_std` crate，所有内核都是 `const fn`。`tabsmith-macros` 也调用它们：`model!(name, "path")` 在应用编译时用运行时校验模型包，并生成一个模块——模型的输入契约是类型，权重是常量，每棵树是嵌套 `if` 的函数，`predict` 的算术相同。因此编译进代码的模型与运行时的预测完全相同；`exp` 是写在内核 crate 里的 libm 算法，两者在所有平台上、在编译器里也相同（D17；见 `tabsmith-macros` 的 `tests/equivalence.rs`、`tests/portable.rs` 和 `tests/const_eval.rs`）。应用只需依赖 `tabsmith` 一个 crate：它把内核重新导出为 `tabsmith::embedded`，把宏提供为 `tabsmith::model!`，生成的代码经由前者调用内核；打开 `runtime` 特性后还有 `tabsmith::runtime`。`examples/embedded-predict` 把三个模型编译进可在 Cortex-M4F 微控制器上运行的库，其中一个是通过 `tabsmith::model!` 编译的、从 XGBoost 导入的模型（D14）。

输入区域上的规则走 `tabsmith_runtime::audit`（D18）：`tabsmith audit`、`Predictor::audit` 和 `model!(…, rule(…))` 读同一种文本，用内核的界搜索特征盒子，每个反例都用 `predict_one` 确认，每个证明都用 `tabsmith_embedded::rules` 的 `const fn` 再走一遍，编译进代码的模型还把它交给编译器。

XGBoost 和 LightGBM 训练的模型经 `tabsmith_workflow::import` 进入（D19）：`tabsmith import` 读取 XGBoost 的 JSON 或 LightGBM 的文本，按前序重新编号每棵树，把树排成运行时的顺序，写出和其他模型包一样的模型包：恒等变换、状态 `imported`，附注写明和库有多接近。XGBoost 模型声明 `"sum": "f32"`，所有遍历都按 XGBoost 的方式相加叶子，所以 margin 逐位一致；某字段的切分把缺失值两边都送时，该字段拒收缺失值。运行时、宏和内核都不关心模型包从哪里来。

### 设备

训练前先计算 `DevicePlan`：请求的设备、编译进来的后端、探测到的硬件（只读）、选中的后端、精度、认证状态、数据放置、拷贝路径和内存估计。训练后由 `DeviceReceipt` 记录实际运行情况以及是否与计划一致。不会静默回退：未编译进来、不存在或无法以所需精度训练的设备都会报错。

GPU 训练通过 Cargo 特性 `vulkan` 和 `cuda`（CLI 为 `gpu`）编译进来，使用 Burn 的 CubeCL 后端，开启核融合、关闭 autotune（autotune 按计时选择内核，两个进程可能训练出不同的权重）。计算能力 8.0 及以上的 CUDA 设备用 TF32 计算 f32 矩阵乘法，因此需要 `execution.precision = "tf32"`；Vulkan 按 fp32 计算。`auto-certified` 只会使用列在 `certified_devices.json` 中（来自 `tools/gpu_certify.py` 的证据，见 `reports/gpu/`）、且成本模型预计至少快一倍的 GPU。`gbdt` 始终在 CPU 上训练。这些规则背后的理由见 [design-decisions.md](design-decisions.md)（D5、D11）。
