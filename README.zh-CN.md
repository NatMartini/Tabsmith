<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
  <img src="docs/assets/logo-light.svg" alt="Tabsmith 标志：铁砧上的一张小表格" width="112">
</picture>

# Tabsmith

**把 XGBoost 或 LightGBM 模型编译进你的 Rust 代码：`no_std`，不分配内存，XGBoost 的 margin 逐位一致。**

还没有模型？不用 Python，[从 CSV 训练一个](#从-csv-训练模型)。

[![CI](https://github.com/NatMartini/Tabsmith/actions/workflows/ci.yml/badge.svg)](https://github.com/NatMartini/Tabsmith/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/NatMartini/Tabsmith?include_prereleases)](https://github.com/NatMartini/Tabsmith/releases)
[![crates.io](https://img.shields.io/crates/v/tabsmith.svg)](https://crates.io/crates/tabsmith)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#许可)
[![库需要 Rust 1.88+](https://img.shields.io/badge/rust%20%28libraries%29-1.88%2B-orange.svg)](#安装)

[English](README.md) · [快速上手](#快速上手) · [安装](#安装) · [训练](#从-csv-训练模型) · [四种交付方式](#四种交付方式) · [检查模型](#检查模型做了什么) · [导入](#导入-xgboost-或-lightgbm-的模型) · [Tabsmith 与 Python 对比](#tabsmith-与-python-对比) · [文档](#文档)

</div>

`tabsmith import` 把 XGBoost 或 LightGBM 训练的梯度提升模型变成模型包（bundle），`tabsmith::model!` 再把模型包编译进你的 crate，
成为普通的 Rust 代码：输入是类型，树是常量，不分配内存，不需要 `std`，一直用到微控制器上。你的 crate 编译时，编译器会用模型包里的示例
核对模型，并算出它的输出在所有可能输入上的范围；Kani 模型检查器还能证明预测永远不会 panic，每棵树都不超出它在范围里的那一份。

## 快速上手

在训练模型的 Python 里保存它：

```python
booster.save_model("model.json")   # XGBoost：JSON 格式（不是二进制的 .ubj）
booster.save_model("model.txt")    # LightGBM：文本格式
```

在你的 crate 目录下，用 [`tabsmith` 命令](#安装)把它变成模型包，再加上这个库：

```sh
tabsmith import model.json --out bundles/xgb --target defect --labels ok,defect
#   imported XGBoost 3.4.1 (binary:logistic; 300 trees, 28240 nodes, 15 features) as bundle b-… at bundles/xgb
#   outputs: the library's margins, bit for bit, for every input it accepts (inputs are rounded to f32 as it rounds them)
#   missing values: refused in humidity, voltage_drop (their splits send one both ways); accepted in the other 13 fields
#   self-check: passed (5 examples)
cargo add tabsmith
```

把模型包编译进代码，然后预测：

```rust
tabsmith::model!(defects, "bundles/xgb");   // crate 编译时读取并校验模型包

fn main() -> Result<(), tabsmith::embedded::InputError> {
    let reading = defects::Input {
        temp_mean: Some(71.4),    // 每个输入一个有类型的字段：名字写错就编译不过
        vibration_rms: Some(1.42),
        ..defects::EXAMPLES[0]    // 其余 13 个字段取自模型包里的一个示例
    };
    let p = defects::predict(&reading)?;
    let margin = defects::outputs(&defects::features(&reading)?)[0];   // XGBoost 的 margin，精确到最后一位
    println!("{} (p = {:.3}, margin {margin})", p.label, p.probability);
    Ok(())
}
```

你得到的：

- **普通的 Rust 代码。** `defects` 是一个模块：有类型的 `Input`、本身就是 `const fn` 的 `predict`，树都是常量。预测不需要 `std`，也不分配内存：[examples/embedded-predict](examples/embedded-predict) 就这样（加上 `kani` 选项）编译了一个导入的 XGBoost 模型，CI 为 Cortex-M4F 微控制器和 WebAssembly 构建它，并运行它的证明。
- **XGBoost 的 margin，逐位一致。** 对它接受的每个输入，`defects::outputs` 都给出和 Linux 上的 XGBoost 用 `predict(…, output_margin=True)` 算出的相同结果，精确到最后一位。二分类模型的起始 margin 要经过 C 库的 `logf`，而 Windows 的 C 运行时对一些输入的舍入与 glibc 不同，所以 Windows 上的 XGBoost（或者换用其他 C 库时；macOS 没有测过）可能让这类模型从差一个 ulp 的起点开始；模型包在任何平台上都保持 Linux 上的 margin（[见下文](#导入-xgboost-或-lightgbm-的模型)）。在 300 棵和 1,200 棵树的模型上，各 10 万行里模型包接受的每一行都得到了 Linux 上的 XGBoost 算出的 margin（[reports/import](reports/import/2026-11-06-windows-x86_64/)）。概率由这个 margin 在 f64 中算出，XGBoost 在 f32 中算，两者可能在第 8 位有效数字上差几个单位。
- **范围与证明。** 编译器会重放模型包里的示例，并算出 `defects::OUTPUT_BOUNDS`，即 margin 在所有可能输入上的范围；`rule(…)` 把关于一个输入区域的断言变成编译期检查（[见下文](#检查模型做了什么)）。`kani` 选项（`tabsmith::model!(defects, "bundles/xgb", kani)`）会生成证明，由 `cargo kani` 用 [Kani](https://github.com/model-checking/kani) 模型检查器检查：对每个输入，预测都不会 panic，每棵树的代码就是运行时的遍历，每棵树都不超出它在范围里的那一份。各棵树加起来仍在范围内，靠的是三条单独证明的引理和加法的顺序；加法顺序只有测试，没有证明。概率的范围没有证明（[证明覆盖了什么](docs/technical-report.md#8-limitations-and-future-work)）。

它的局限：

- **LightGBM 在误差界内。** 它的叶子是 f64，模型包里是 f32，所以原始得分落在导入时算出并打印的误差界内（以 300 棵树的二分类模型为例，界为 2.3e-5，实测 7e-7），前提是输入本身是 f32 值。它的单调约束不会带进模型包。
- **会被拒绝并说明原因的模型：** 类别切分、`dart`、`gblinear`、随机森林、经过其他链接函数的输出（如 `reg:logistic`）、排序、二进制的 `.ubj` 格式等（[完整列表](docs/import.md#中文)）。某字段的切分有的把缺失值送往左边、有的送往右边时，该字段拒收缺失值（[原因](docs/import.md#中文)）。0.6 的下一步：像 XGBoost 和 LightGBM 那样，按每个切分自己的方向处理缺失值；然后是类别切分。
- **假定 IEEE 754 运算，包括次正规数。** 编译后模型的 `self_check()` 会在设备上逐位核对模型包里的示例，但它检验的是这些示例，不是浮点单元本身：把次正规数清零的处理器可以通过检查，其他输入的预测却仍可能不同。
- **证明的开销随模型增长。** 范围证明在任何规模下都只要几秒，但遍历证明随整个集成增长：集成共 854 个节点时，每棵树约需 7 秒、1.3 GB 内存；3,610 个节点时约需 32 秒、5.7 GB。超过 3,610 个节点的模型还没有人证明过。按实测的趋势（[reports/kani](reports/kani/2026-11-05-wsl-linux-x86_64/)），上面这个 28,240 个节点的模型，每个遍历证明约需 4 分钟、超过 40 GB 内存，300 棵树共约 20 小时。`cargo kani --harness` 能把时间分开，却分不开单个证明的内存。Kani 不能在 Windows 上运行（[技术报告](docs/technical-report.md#8-limitations-and-future-work)）。

## 安装

库，给你的 Rust 代码用（Rust 1.88+）：

```sh
cargo add tabsmith                      # tabsmith::model!：把模型包编译进你的代码（no_std，不分配内存）
cargo add tabsmith --features runtime   # 再加上 tabsmith::runtime：程序运行时加载模型包
```

`tabsmith` 命令，用来导入、训练、预测、提供服务和审计。预编译二进制（Linux x86_64/arm64、macOS Intel/Apple Silicon、Windows）：

```sh
# Linux / macOS
curl -fsSL https://github.com/NatMartini/Tabsmith/releases/latest/download/install.sh | sh
# Windows (PowerShell)
irm https://github.com/NatMartini/Tabsmith/releases/latest/download/install.ps1 | iex
```

使用 Cargo（Rust 1.95+）：

```sh
cargo install tabsmith-cli          # 编译出 `tabsmith` 命令
cargo binstall tabsmith-cli         # 或下载预编译版本
```

从源码安装：

```sh
git clone https://github.com/NatMartini/Tabsmith tabsmith && cd tabsmith
cargo install --path crates/tabsmith-cli --locked
```

## 从 CSV 训练模型

还没有模型？`tabsmith train` 不用 Python，就能从 CSV 或 Parquet 文件训练出一个。它生成的模型包和导入的模型包有同样的交付方式：

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pipeline-zh-dark.svg">
  <img src="docs/assets/pipeline-zh-light.svg" alt="CSV 或 Parquet 文件进入 tabsmith train：切分并检查泄漏，只在训练行上拟合预处理，训练线性、MLP 和 GBDT 模型，在验证集上选择，在没见过的行上测试一次。结果是一个经过校验的模型包，有四种交付方式：用 tabsmith-runtime 放进 Rust 应用，用 model! 编译进代码，编译成 WebAssembly 在网页中运行，或用 tabsmith serve 作为 HTTP 服务。">
</picture>

```console
$ tabsmith sample-data machines.csv
$ tabsmith train machines.csv --target defect --group device_id
· data machines.csv: 10000 rows × 25 columns, binary target `defect` (positive "1": 1289 rows, negative "0": 8711 rows)
· run-001: training linear (up to 1740 steps)
· run-001: completed (early stopping after epoch 39; weights of best epoch 29 kept)
· run-002: training small-mlp (up to 3480 steps)
· run-002: completed (early stopping after epoch 13; weights of best epoch 5 kept)
· run-003: training gbdt (up to 400 steps)
· run-003: completed (early stopping after epoch 62; weights of best epoch 37 kept)

comparison on the validation split (metric: balanced_accuracy)
  run      candidate  balanced_accuracy  AUC     F1      params  p95 latency  train time
  run-001  linear     0.7644             0.8385  0.4602  36      1 µs         88 ms
  run-002  small-mlp  0.7665             0.8427  0.4843  1697    1 µs         117 ms
  run-003  gbdt       0.7565             0.8490  0.4894  2257    2 µs         78 ms

chosen on validation: run-002 (small-mlp)
test split (1386 rows, used once): balanced accuracy 0.7729  AUC 0.8250  F1 0.4624  precision 0.3325  recall 0.7588
bundle: bundles/run-002 (b-…, evaluated; self-check passed)

$ tabsmith predict --input new.csv --keep unit_id   # 输出预测 CSV
$ tabsmith serve                                    # 在 :8080 提供 HTTP API
```

*（下面这些命令的真实输出，有删节：省略了进度行和部分表格列。完整输出见[验收报告](reports/implementation-acceptance.md#one-command-tabsmith-train)。）*

Tabsmith 把一个 CSV 或 Parquet 文件变成一个**经过测试、自包含的模型包（bundle）**，任何 Rust
程序只需一个很小的依赖 `tabsmith-runtime` 就能加载。它覆盖的是整件工作，而不只是模型：切分数据（你要求时按实体或按时间），
只从训练行学习预处理，训练线性基线、小型神经网络和梯度提升树，公平地比较它们，测试集只用一次，
再把胜出的模型连同预处理、schema 和评价证据一起打包。新数据到来时，它会重新训练，并在两个模型都没见过的行上
告诉你新模型是否比已经交付的模型更好。

0.5 版支持**表格二分类、多分类和回归**（流失、缺陷、欺诈、故障类型、剩余寿命……）。在 CPU 上训练，也可以把神经网络放到
GPU（Vulkan、CUDA）上训练；运行时还能编译成 WebAssembly 在网页中运行，模型也可以直接编译进你的 Rust 代码，
一直用到没有标准库的微控制器上。XGBoost 或 LightGBM 训练的模型也可以[导入](#导入-xgboost-或-lightgbm-的模型)，用同样的方式交付，XGBoost 的 margin 逐位一致。尚未完成的部分见[状态](#状态)；为什么这样设计，见
[设计决策](docs/design-decisions.md)和[技术报告](docs/technical-report.md)。

手头没有数据？生成一份逼真的合成数据集（CC0）并在上面训练：

```sh
tabsmith sample-data machines.csv                       # 1 万行，目标列 `defect`
tabsmith train machines.csv --target defect --group device_id
tabsmith sample-data new.csv --rows 200 --seed 7       # 一些新数据
tabsmith predict --input new.csv --keep unit_id --output predictions.csv
tabsmith report                                         # HTML 报告，位于 .tabsmith/reports/
```

`--group device_id` 让同一台设备的所有行留在同一个子集里（客户、病人、设备——凡是有重复行的实体都应这样做）。
如果每一行都有唯一的键，请改用 `--id <列名>`。

其他任务用法相同，`--task` 选择 recipe：

```sh
tabsmith sample-data modes.csv --task multiclass        # 目标列 `failure_mode`：none、bearing、overheat、seal
tabsmith train modes.csv --target failure_mode --group device_id --task multiclass
tabsmith sample-data hours.csv --task regression        # 目标列 `remaining_hours`
tabsmith train hours.csv --target remaining_hours --group device_id --task regression
```

## 为什么用 Tabsmith

- **用上你已有的模型。** `tabsmith import` 把 XGBoost 或 LightGBM 的模型变成模型包：XGBoost 的 margin 逐位一致，LightGBM 的原始得分在它报告的误差界内。在 Python 里训练的模型就能像 Tabsmith 训练的一样交付、编译进代码和审计（[见下文](#导入-xgboost-或-lightgbm-的模型)）。
- **把模型编译进你的代码。** `tabsmith::model!` 在你的 crate 编译时把模型包变成 Rust 代码：输入是类型，不分配内存，不依赖 `std`，在所有平台上与运行时逐位相同。在嵌入式示例中，Kani 模型检查器证明了它的预测对任何可能的输入都不会 panic，而且编译后的每棵树对任何输入都给出与运行时相同的位、不超出它在范围里的那一份（[见下文](#编译进你的代码)）。
- **证明模型做了什么，或者指出它在哪里没做到。** `tabsmith audit` 对一个区域内的每个输入检查一条规则，例如“25 岁以下、没有资本收入的人，不会被以 99% 的把握预测为高收入”：要么给出证明，要么给出一个违反规则的输入，这个输入像其他输入一样被预测过。树模型上是精确的；编译进代码的模型可以带上由编译器检查的规则（[见下文](#检查模型做了什么)）。
- **交付时不需要 Python。** 你的应用只依赖 `tabsmith-runtime`（没有 Burn、没有 Polars、没有 Python）。示例应用是一个 1.9 MB 的二进制文件。
- **在生产中真正重要的地方够快。** 单条预测在微秒级，从进程启动到第一次预测约 1 毫秒，内存约 12 MB（[见下方数字](#tabsmith-与-python-对比)）。
- **一条命令，默认安全。** `tabsmith train data.csv --target y` 依次完成切分 → 预处理 → 训练三个模型 → 在验证集上比较 → 测试一次 → 打包。每一步都有记录、可复现。
- **训练速度接近 LightGBM，全是安全 Rust，算术精确。** 树的直方图是整数和，工作线程自旋等待，所以线程数和各种优化都改变不了模型的任何一个字节。在 Covertype 的 581,012 行上：8.0 秒，LightGBM 6.3 秒，XGBoost 12.2 秒，同一台机器，同样的行和设置，准确率分别是 0.8985、0.8903 和 0.8546；在较小的数据上 LightGBM 仍然快 1.5 到 1.8 倍（[实测](reports/training/2026-11-01-wsl-linux-x86_64/)）。
- **质量与 scikit-learn 一致。** 预处理与 scikit-learn 相差约 2e-7，线性模型与 scikit-learn 在同一目标函数上的最优值相差约 0.1%，指标相差在 1e-12 以内（[实测](reports/implementation-acceptance.md#reference-check-against-scikit-learn)；CI 用[冻结的参考值](fixtures/reference/)以 1e-5、1% 和 1e-12 为界检查）。
- **逐位确定。** 同样的数据和设置得到同样的权重：中断的训练续训后与不中断的训练逐位相同，在 CPU 和经过认证的 GPU 上都是如此（[GPU 上为此做了什么](docs/design-decisions.md#d5-determinism-is-a-contract)）。树在任何操作系统、任何线程数下都相同，因为直方图是整数和（[原因](docs/design-decisions.md#d15-the-trees-add-integers-on-workers-that-spin)）：CI 在 Linux、macOS 和 Windows 上比较它们的字节，[报告](reports/training/2026-11-01-wsl-linux-x86_64/#windows)显示 Windows 和 Linux 上 1 到 16 个线程的权重相同。
- **很难犯错。** 预处理只在训练行上拟合，每个数据版本的测试集只用一次，可以按实体（`--group`）或按时间（`--time`）切分，名字像 id（`*_id`）的整数列有重复值、又没有指定分组时会停下来，拒绝而不是静默回退，模型包经过完整性校验，错误信息告诉你下一步该做什么。它挡不住所有泄漏：完全相同的行和其他行一样被分开；它认不出的实体会被逐行切分，除非你指明那一列。
- **知道自己知道多少。** Tabsmith 训练的模型包带有 conformal 校准，因此每条预测都附带指定覆盖率的区间或预测集，还带有各输入的置换重要性。树模型可以在单调约束下训练，模型包加载器和编译器都会验证这一约束。`tabsmith serve` 会对照训练统计量报告输入漂移。导入的模型包没有校准、没有置换重要性，也没有训练统计量，所以 `serve` 不对它报告漂移。
- **可信的更新。** 新数据 → 新的 Run；旧模型包和新模型在同一批没见过的行上打分；应用只在新包通过自检后才切换，并且可以回退。

## 四种交付方式

| 交付方式 | 用法 | 由什么运行模型 |
|---|---|---|
| [在 Rust 应用中](#在-rust-应用中) | `Predictor::load` | `tabsmith-runtime`，一个很小的依赖：没有 Burn、没有 Polars、没有 Python |
| [编译进你的代码](#编译进你的代码) | `tabsmith::model!` | 基于 `tabsmith-embedded` 生成的 Rust 代码：`no_std`，不分配内存 |
| [在网页中](#在网页中) | 编译成 WebAssembly 的运行时 | 浏览器标签页；数据不会上传 |
| [作为 HTTP 服务](#作为-http-服务) | `tabsmith serve` | `tabsmith` 命令，通过 HTTP 收发 JSON |

### 在 Rust 应用中

```toml
[dependencies]
tabsmith-runtime = "0.5"
```

```rust
use tabsmith_runtime::{LoadOptions, Predictor, Record};

fn main() -> Result<(), tabsmith_runtime::TabsmithError> {
    // `tabsmith train` 打印出的模型包（从 CSV 训练模型：设备缺陷合成数据）。
    let model = Predictor::load("bundles/run-002", LoadOptions::cpu())?;
    let reading = Record::new()
        .with("line", "B")
        .with("shift", "night")
        .with("supplier", "S3")
        .with("hours_in_service", 12_000)
        .with("temp_mean", 71.4)
        .with("vibration_rms", 1.42)
        .with("calibration_offset", None::<f64>) // 缺失值按训练时的方式填补
        /* … 模型用到的其余所有字段 … */;
    let p = model.predict_one(&reading)?;
    println!("{} (p = {:.3})", p.label, p.probability().unwrap_or_default());
    Ok(())
}
```

模型用到的每个字段都是必需的（用 `None` 表示缺失值；见模型包里的 `input.schema.json`），
`examples/input.json` 中有完整的记录。预测结果随任务而定：分类模型用 `probability()`，多分类的每个类别概率用
`probabilities()`，回归用 `value()`。用 `cargo add tabsmith --features runtime` 时，同样的 API 在 `tabsmith::runtime` 里。

也可以用 `predict_serialize` 直接预测你自己的 `#[derive(Serialize)]` 结构体。错误包含错误码、字段、期望值和下一步建议；
`{:?}` 会打印完整报告。在运行中的服务里热切换模型：`PredictorHandle::try_update` 只在新包加载并通过自检后才切换
（输入/输出契约发生变化时默认拒绝，除非你显式允许）；`rollback_to` 可以切回旧包。见 [examples/predict-app](examples/predict-app)。

### 编译进你的代码

用 `tabsmith::model!`（`cargo add tabsmith`；宏来自 [`tabsmith-macros`](crates/tabsmith-macros)），模型包会在你的 crate
编译时变成 Rust 代码：不需要加载文件，不分配内存，也不需要标准库：

```rust
tabsmith::model!(defects, "bundles/run-003");   // 编译时校验

let reading = defects::Input {
    line: Some(defects::Line::B),       // 字段名或类别写错都编译不过
    hours_in_service: Some(12_000.0),   // None 按训练时的方式填补
    ..defects::EXAMPLES[0]
};
let p = defects::predict(&reading)?;
```

网络调用的就是运行时自己的内核。每棵树生成为一个嵌套 `if` 的函数，算术完全相同：

```rust
const fn tree_0(x: &[f32; N_FEATURES]) -> f32 {
    if x[24] <= 0.2705937f32 {
        if x[23] <= 1.4444073f32 { /* ... */ } else { /* ... */ }
    } else {
        if x[21] <= -0.09460988f32 { /* ... */ } else { /* ... */ }
    }
}
```

所以生成的代码在所有平台上都与 `tabsmith-runtime` 逐位相同：测试在 9 个模型包、每个数千条随机记录上检查这一点，还在每个分裂的精确阈值上检查，
CI 在 Linux、macOS 和 Windows 上运行这些测试。单次预测比运行时从 `Record` 预测快 12–57 倍（台式机 CPU 上 0.06–0.33 µs）。
和遍历树的数组相比，生成代码在真实模型上快 2–2.8 倍，在微控制器上少占三分之一 flash（[reports/inference](reports/inference/2026-10-31-windows-x86_64/)）。

编译器也能运行模型。对每种模型，`predict` 都是 `const fn`，它调用的每个内核也是，包括 `exp`：它移植自 libm，对全部 2^32 个 `f32` 输入都与 libm 逐位相同。
你的 crate 编译时，编译器会预测模型包里的示例，结果必须与运行时逐位相同，否则 crate 不能编译；你自己的常量也可以是预测结果（[reports/const](reports/const/2026-11-06-windows-x86_64/)）：

```rust
const RISK: f64 = match defects::predict(&READING) {
    Ok(p) => p.probability,
    Err(_) => panic!("模型拒绝的读数"),   // 是编译错误，不是运行时崩溃
};
```
[examples/embedded-predict](examples/embedded-predict) 编译了两个 Tabsmith 训练的模型包和一个从 XGBoost 导入的模型包，可以为 Cortex-M4F 微控制器构建。它的 `power_on_self_test` 会重放模型包的示例：CI 在自己的机器上运行它，对微控制器只做构建，还没有在微控制器上运行过。
Kani 模型检查器证明了：它的预测对任何可能的输入都不会 panic；每棵树生成的代码对任何输入都与运行时遍历数组的结果逐位相同；
每棵树在任何输入区域上都不超出它在范围里的那一份（[reports/kani](reports/kani/2026-11-05-wsl-linux-x86_64/)）。

### 在网页中

同一个运行时，原样编译成 WebAssembly：[examples/wasm-predict](examples/wasm-predict) 在浏览器中加载模型包，校验每个文件的
SHA-256、执行自检，按输入 schema 生成表单，并在微秒级完成预测。数据不会上传。在线试用：<https://natmartini.github.io/Tabsmith/>
（由 [Pages 工作流](.github/workflows/pages.yml)构建；仓库启用 GitHub Pages 后页面即可访问）。

### 作为 HTTP 服务

```sh
tabsmith serve --port 8080              # 最新的已评估模型包，或 --bundle <目录>
curl -s localhost:8080/predict --data-binary @bundles/run-002/examples/input.json
# {"bundle_id":"b-…","predictions":[{"is_positive":true,"label":"1","prediction_set":["0","1"],"probability":0.5369…},…]}
```

接口：`POST /predict`（一条记录、一个数组或 `{"records": [...]}`）、`GET /schema`、`GET /health`、
`GET /stats`（模型包加载以来收到的输入与它自带的训练统计量的对比：每个数值字段标准化后的均值和离散度、每个类别字段未见过的类别比例，以及发生漂移的字段；导入的模型包没有训练统计量，`/stats` 对它只统计输入、给出原始值的均值和离散度，不报告漂移，并在附注里说明这一点），
以及带 `--allow-reload` 时的 `POST /reload`（只能加载同一目录下的模型包）。服务没有身份认证和超时，默认只监听 `127.0.0.1`；
对外开放前请先看 [SECURITY.md](SECURITY.md)。

## 检查模型做了什么

测试只检查它试过的行。`tabsmith audit` 对一个区域内的每个输入判定一条规则：

```sh
tabsmith audit --rule 'age in 17..=25, capital_gain == 0, capital_loss == 0 => probability <= 0.99'
#   holds: a proof of 338266 boxes, checked again (676531 boxes visited, 7.91 s)
tabsmith audit --rule '_ within 3 sd => value <= 600000'
#   fails: value 695384.6 for the input {"households": 499, "housing_median_age": 28, "latitude": 32.84, ...}
tabsmith audit --stability 0.05 --input people.csv
#   record 10: ">50K" can change to label "<=50K", probability 0.074357: capital_gain 0 → 1, capital_loss 0 → 1
```

规则写成 `条件 => 结论`。条件限定一个字段（`age in 17..=25`、`hours <= 20`、`workclass in ["Private", "State-gov"]`、`temp within 2 sd`，或者用 `_ within 3 sd` 限定其余所有数值字段），结论限定概率、标签或数值。搜索把区域切成特征盒子，每个类别保持独热，直到每个盒子的界都能判定结论，或者找到一个让结论不成立的输入。树模型上是精确的；网络用区间界证明、用预测过的点反驳。反例是一条记录，用 `predict_one` 预测，只有这次预测确实违反规则才报告；证明在报告前会再复核一遍。预算按盒子数计，所以每台机器给出相同的答案。

“每个输入”指模型接受的每个输入。在 California Housing 上，训练目标最高 500,001 美元的梯度提升模型，对一个各项数值都在训练均值 3 个标准差以内、但组合在任何普查里都不存在的街区，预测 695,384 美元。在 Adult 上，抽查的 60 人中有 15 个被预测年收入超过 5 万美元的人，在资本收益和资本损失从 0 美元变成 1 美元时，概率降到 2% 到 20%（其中 7 人没有任何其他改动；数据里没有人同时有这两项）：树在“资本收益 ≤ 0”处切分，所以 1 美元也算有资本收益，而训练中资本收益很小的人收入较低（[reports/rules](reports/rules/2026-11-06-windows-x86_64/)）。

编译进代码的模型可以带上规则，由编译器检查：

```rust
tabsmith::model!(defects, "bundles/run-003",
    rule(hours_in_service in 0..=1000, _ within 2 sd => probability <= 0.82),
);
```

宏在 crate 编译时审计每条规则。不成立的规则是编译错误，并给出一个违反它的输入；成立的规则带着证明，编译器用模块自己的界、以自己的浮点运算再把证明走一遍（[设计决策 D18](docs/design-decisions.md#d18-rules-are-proved-over-regions-with-categories-kept-one-hot)）。

## 导入 XGBoost 或 LightGBM 的模型

在 Python 里训练的梯度提升模型可以变成模型包（见[快速上手](#快速上手)），上面的一切都能用在它上面：`predict`、`serve`、`model!`、网页和 `audit`，只有下文所说的几点限制。
`--labels`、`--features`、`--target` 和 `--threshold` 用来给出模型文件里没有的信息（[docs/import.md](docs/import.md)）。

模型包执行的是 XGBoost 的算术，而不是近似。XGBoost 把 `x < s` 送往左边，Tabsmith 是 `x <= t`，所以 `t` 取紧挨 `s` 下方的 f32；叶子按 XGBoost 的顺序在 f32 中相加，起点是它的起始 margin。二分类模型的起点是 `-logf(1/p - 1)`，而不同 C 库对 `logf` 的舍入不同（glibc 和 Windows CRT 在 501,924 个 f32 输入上不同），所以 Windows 上的 XGBoost 可能让这类模型从和 Linux 上差一个 ulp 的起点开始。导入自带移植到 Rust 的 glibc `logf`，在每个正 f32 上都与 glibc 相同，所以模型包在任何平台上都从 Linux 上的起点开始。在 300 棵和 1,200 棵树的模型上，各 10 万行里模型包接受的每一行都得到了 Linux 上的 XGBoost 算出的 margin，直到最后一位；如果用正确舍入的 `logf`，base score 落在这类输入上的模型，12,000 个 margin 里会有 1,498 个差一个 ulp。LightGBM 的叶子是 f64，模型包存最接近的 f32，它的原始得分落在导入报告的误差界内（以 300 棵树的二分类模型为例，界为 2.3e-5，实测 7e-7），前提是输入本身是 f32 值（[reports/import](reports/import/2026-11-06-windows-x86_64/)）。

每个切分把缺失值送往一边。如果存在一个值在该字段的每个切分上都走同一边，导入就用它填补，结果仍然精确；如果各切分方向不一致（训练时就有缺失值的字段通常如此），该字段拒收缺失值，而不是给出和库不同的预测。类别切分、其他链接函数、随机森林和 dart 会说明原因并拒绝（[docs/import.md](docs/import.md)）。导入的模型包没有训练统计量，所以 `audit` 和 `rule(…)` 只接受 `temp_mean in 20..=80` 这样的范围，不接受 `within k sd`，`--stability` 也会被拒绝；`serve` 的 `GET /stats` 只给出输入原始值的均值和离散度，不报告漂移。它也没有 conformal 校准，所以预测不带区间或预测集。

## 新数据到来时

在文件末尾追加（或替换文件），然后再次运行 `tabsmith train`：

```console
$ tabsmith train
· new data version: machines.csv is now snapshot s-dc9fc115c6c7, while run-001, run-002, … used snapshot s-0a8635d0d212. …
…
chosen on validation: run-009 (gbdt)
test split (1844 rows, used once): balanced accuracy 0.7658  AUC 0.8250  F1 0.4969  precision 0.3720  recall 0.7481
previous bundle bundles/run-002 (run-002) on the 1844 test rows it never saw: balanced accuracy 0.7737  AUC 0.8334  F1 0.4936  …
new model run-009 on the same 1844 rows: balanced accuracy 0.7658  AUC 0.8250  F1 0.4969  …
  → about the same: the balanced accuracy difference (-0.0080) is below the ±0.023 resolution of 1844 rows
  `tabsmith predict` uses the newest evaluated bundle; to keep serving the previous one pass --bundle bundles/run-002
bundle: bundles/run-009 (b-…, evaluated; self-check passed)
```

*（[验收运行](reports/implementation-acceptance.md#one-command-tabsmith-train)的删节输出：在文件末尾追加了 3,000 行来自偏移分布的数据；你的 run 编号可能不同。）*
这里已交付的模型在同一批没见过的行上仍略好一些，而且差异在噪声范围内，所以可以继续使用它。在未改变的数据上再次运行
`tabsmith train`，它会保留已有的模型包，而不会再造一个副本。

`predict` 会对模型从未见过的类别（新的月份、产品或代码）发出警告。

## Tabsmith 与 Python 对比

用标准 Python 技术栈（pandas + scikit-learn `ColumnTransformer` + `LogisticRegression` / `MLPClassifier` /
`HistGradientBoostingClassifier`）完成同一任务：相同的行、切分、特征和训练设置，同一台机器。用
[`tools/bench/bench.py`](tools/bench/bench.py) 复现；完整结果和日志见
[reports/benchmarks](reports/benchmarks/2026-11-01-wsl-linux-x86_64/)。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench-zh-dark.svg">
  <img src="docs/assets/bench-zh-light.svg" alt="Tabsmith 的小型 MLP 与 scikit-learn 的 MLPClassifier 对比，越低越好：冷启动 1 ms 对 770 ms，应用内单次预测 2.9 µs 对 2.4 ms，内存峰值 12 MB 对 162 MB，应用交付 1.9 MB 对 354 MB 的 Python 环境。">
</picture>

*小型 MLP 与 scikit-learn 的 `MLPClassifier` 对比，每一行各用自己的线性刻度；三对模型的全部数字见下表。
图由 [`tools/readme_assets.py`](tools/readme_assets.py) 根据报告的 `results.json` 绘制。*

<!-- BENCH:START -->
Machine: AMD Ryzen 9 9950X3D2 16-Core Processor, 32 logical CPUs, Linux 6.6.87.2-microsoft-standard-WSL2. Data: 10000 rows (synthetic equipment-defect sample), same split, features and settings on both sides. Python 3.14.4, scikit-learn 1.9.1, pandas 3.1.0, numpy 2.5.4. Tabsmith's linear, small-mlp and gbdt candidates stand next to scikit-learn's LogisticRegression, MLPClassifier and HistGradientBoostingClassifier (HGB). Tabsmith's networks train on one thread and its trees on up to 12; scikit-learn runs with its defaults.

| | Tabsmith linear | scikit-learn logistic | Tabsmith small-mlp | scikit-learn MLP | Tabsmith gbdt | scikit-learn HGB |
|---|---|---|---|---|---|---|
| Test balanced accuracy | 0.7528 | 0.7516 | 0.7729 | 0.7314 | 0.7356 | 0.7260 |
| Test ROC AUC | 0.8202 | 0.8209 | 0.8250 | 0.7928 | 0.8220 | 0.8172 |
| Epochs / rounds / solver iterations | 39 | 25 | 13 | 13 | 62 | 62 |
| Training time | 0.09 s | 0.05 s | 0.13 s | 0.15 s | 0.08 s | 3.93 s |
| Single-record prediction in an app (p50) | 2.6 µs | 2326.3 µs | 2.9 µs | 2413.1 µs | 3.7 µs | 3709.3 µs |
| Single-record prediction (p99) | 5.2 µs | 4450.8 µs | 6.0 µs | 4909.9 µs | 14.2 µs | 6217.3 µs |
| Batch prediction from records | 4,659,031 rows/s | 448,437 rows/s | 3,458,234 rows/s | 214,183 rows/s | 2,742,566 rows/s | 340,452 rows/s |
| Batch prediction from a table in memory | 6,462,791 rows/s | 713,870 rows/s | 5,048,756 rows/s | 373,519 rows/s | 3,622,087 rows/s | 603,976 rows/s |
| Batch prediction from records, Tabsmith on one thread | 921,550 rows/s | – | 662,739 rows/s | – | 441,195 rows/s | – |
| Cold start: new process, load model, predict 1 record | 1 ms | 738 ms | 1 ms | 770 ms | 1 ms | 797 ms |
| Peak memory of that process | 12 MB | 162 MB | 12 MB | 162 MB | 12 MB | 165 MB |
| Model artifact | 0.0 MB | 0.0 MB | 0.0 MB | 0.1 MB | 0.1 MB | 0.3 MB |

| Deployment footprint | Tabsmith | Python |
|---|---|---|
| What the application ships | 1.9 MB binary (depends on tabsmith-runtime only) | 354.4 MB environment (Python + numpy + scipy + scikit-learn + pandas + joblib) |
| Training tool | 29.9 MB `tabsmith` binary | the same environment |
| Train all three candidates from the CSV | 0.49 s for the whole `tabsmith run` process (read, profile, split, preprocess, train, validate, checkpoints), peak 47 MB | 4.15 s for read_csv + three fits (imports and process start not included) |
<!-- BENCH:END -->

结论：质量相当——梯度提升树与 `HistGradientBoostingClassifier` 持平（ROC AUC 0.8220 对 0.8172），小 MLP 在这里比
`MLPClassifier` 更好。Tabsmith 的每个候选都能在不到一秒内训练完。scikit-learn 的 lbfgs 拟合线性模型比 Tabsmith 的小批量 Adam 略快；
`HistGradientBoosting` 在这里的大部分时间花在两边都用的类别权重上（单独测试：有权重 3.3 秒，没有权重 0.13 秒）。Tabsmith 的树最多用 12 个线程，直方图是整数和，
所以结果与线程数无关。真正的差别在于**交付模型**：
- 在应用中单条预测约 3 µs，而不是 2–3 ms；
- 一批记录每秒 270–470 万行，而不是 20–40 万行（4,096 行以上最多用 16 个线程，预测与单线程相同）；
- 新进程 1 ms 就能给出预测，而不是 0.7–0.8 s，内存 12 MB 而不是 160 MB；
- 应用是一个 1.9 MB 的二进制文件，而不是 354 MB 的 Python 环境。

在三个公开数据集（UCI Adult、California Housing、UCI Covertype）上，每个候选在同样的行和切分上都与 scikit-learn 的对应模型持平，
差异在测试集噪声以内（[reports/datasets](reports/datasets/2026-10-31-windows-x86_64/)）。树的训练比 XGBoost 快，比 LightGBM 慢，在最大的数据上很接近，下表都是各自最佳线程数下的结果，同一台机器，同样的行和设置（[reports/training](reports/training/2026-11-01-wsl-linux-x86_64/)）：

| 训练树模型（WSL，秒） | Tabsmith 0.3 | Tabsmith 0.4 | LightGBM | XGBoost |
|---|---|---|---|---|
| California，334 轮 | 0.22 | 0.15 | 0.10 | 0.36 |
| Adult，180 轮 | 0.68 | 0.20 | 0.12 | 0.39 |
| Covertype，40 轮 | 3.71 | 0.92 | 0.85 | 1.74 |
| Covertype，400 轮 | 39.2 | 8.0 | 6.3 | 12.2 |
| Covertype 400 轮后的测试准确率 | 0.8995 | 0.8985 | 0.8903 | 0.8546 |

在两个最小的问题上 LightGBM 仍然快 1.5 到 1.8 倍。Tabsmith 这里全是安全 Rust，模型在任何线程数下逐字节相同，这两个库都不保证这一点：LightGBM 在 Covertype 的 400 轮上用同样的线程数跑两次得到过两个不同的模型，它的量化梯度模式的模型会随线程数变化。

### 否则你需要自己写的部分

| | Tabsmith | 典型的 Python 项目 |
|---|---|---|
| 只在训练行上拟合预处理，推理时原样复用 | 内置，只有一份实现 | 自己写（泄漏和训练/服务偏差的常见来源） |
| 按实体切分（同一客户不会同时出现在训练集和测试集） | `--group` | 自己写 |
| 每个数据版本的测试集只用一次，并有记录 | 强制执行 | 靠自觉 |
| 数据更新后，新旧模型在同一批没见过的行上对比 | `tabsmith train` 自动完成 | 自己写 |
| 模型 + 预处理 + schema + 标签映射 + 证据，在一个经过校验的产物里 | 模型包（bundle） | pickle/joblib + 约定 |
| 崩溃后精确、逐位一致地续训 | `tabsmith resume` | 很少有 |
| 带稳定错误码和下一条命令的可操作错误 | 每个错误都有 | 堆栈跟踪 |

### 与其他工具的关系

| | 它们是什么 | Tabsmith 的不同之处 |
|---|---|---|
| **scikit-learn、LightGBM、XGBoost** | Python 和 C++ 的参考训练库 | Tabsmith 是一个工具做完整件事：从 CSV 到经过校验的模型包，并且不带 Python 交付；它也能导入 LightGBM 和 XGBoost 的树（[见上](#导入-xgboost-或-lightgbm-的模型)）。它的树是朴素的直方图 GBDT（没有采样，没有原生类别分裂）；与 LightGBM 和 XGBoost 相比，质量相当，速度介于两者之间（[见上](#tabsmith-与-python-对比)），LightGBM 的功能更多 |
| **[linfa](https://github.com/rust-ml/linfa)、[smartcore](https://github.com/smartcorelib/smartcore)** | Rust 里仿 scikit-learn 的算法集合 | 它们给你算法；Tabsmith 给你算法周围的工作流：带泄漏检查的切分、唯一的一份预处理实现、测试集台账、模型包、精确续训、conformal 区间，以及带证明的、编译成 `no_std` 代码的模型。Tabsmith 不打算提供所有算法 |
| **[Burn](https://burn.dev)、[candle](https://github.com/huggingface/candle)** | Rust 的深度学习框架 | Tabsmith 用 Burn 训练神经网络，也可以是二者的用户。它的运行时不依赖任何一个：推理只是几百行自己的内核（tabsmith-embedded），和编译进代码的模型共用 |
| **[PyO3](https://pyo3.rs)、ONNX 运行时** | 从 Rust 调 Python，或运行导出的模型 | 两者都把模型留在 Rust 类型系统之外。Tabsmith 的 `model!` 把模型的契约变成类型、权重变成常量，字段或类别写错编译不过，编译器还能给出输出范围并生成证明 |
| **`xgb`、`lightgbm3`、`gbdt`、`ort`；m2cgen、TL2cgen；emlearn** | 运行在 Python 里训练的梯度提升树：在 Rust 里运行，生成 Rust 源代码（m2cgen），或者生成 C 代码在微控制器上运行（TL2cgen、m2cgen）。emlearn 生成的 C 代码针对 scikit-learn 自己的决策树和森林，不针对 XGBoost 或 LightGBM 模型 | Tabsmith 是又一种做法，不是唯一的做法。它把这些放在一起：XGBoost 的 margin 逐位一致、不分配内存的 `no_std` Rust、编译器算出的输出范围，以及 Kani 证明。和这些工具的实测对比目前还没有 |

## 工作原理

```
tabsmith             model! 和数值内核；打开 `runtime` 特性后还有运行时    ← 你的应用依赖它
tabsmith-contracts   配置分层、错误、schema、Run/模型包/评价记录
tabsmith-embedded    数值内核（no_std），运行时和编译进代码的模型共用
tabsmith-runtime     模型包校验、共享变换、模型执行、Predictor        ← ……或者只依赖它
tabsmith-macros      model!：在编译时把模型包变成 Rust 代码
tabsmith-workflow    快照、切分、拟合、训练（Burn：CPU、Vulkan、CUDA；自研 GBDT）、评估、打包、导入 XGBoost 和 LightGBM 模型、报告
tabsmith-cli         `tabsmith` 命令（train、run、compare、evaluate、bundle、predict、serve、audit、import、report……）
```

候选模型是线性模型、小型 MLP（用 [Burn](https://burn.dev) 训练）和梯度提升树（Tabsmith 自己实现的确定性直方图 GBDT）。
GPU 训练需要单独构建（`cargo install tabsmith-cli --features gpu`）；只有在该机器上经过
[认证](docs/design-decisions.md#d11-gpu-training-is-opt-in-planned-and-certified)且预计更快时，才会自动选择 GPU。

每一步也都有单独的命令（`tabsmith plan`、`run`、`compare`、`evaluate`、`bundle build`、`resume`、`audit`、`import`……）——见
`tabsmith --help`、[命令一览](crates/tabsmith-cli/README.md#命令一览)和[文档](#文档)。

## 状态

Tabsmith 0.5 还很年轻。已经可靠且有测试覆盖的部分（322 个自动测试和 17 个文档测试，其中包括驱动真实二进制的进程级测试和性质测试）：
上面三种任务的工作流、精确续训、模型包与运行时、编译进代码的模型（并用 [Kani 证明](reports/kani/)其预测不会 panic、编译后的每棵树就是运行时的树且不超出它在范围里的那一份）、输入区域上的规则（在三个公开数据集上[证明或反驳](reports/rules/2026-11-06-windows-x86_64/)）、从 XGBoost 和 LightGBM 导入的模型（与两个库自己的输出[逐行对照](reports/import/2026-11-06-windows-x86_64/)），以及与 scikit-learn 的参考对照。实测证据：[验收报告](reports/implementation-acceptance.md)（在 0.4 版上完成）覆盖二分类工作流、精确续训、模型包和参考对照；
[三个公开数据集](reports/datasets/2026-10-31-windows-x86_64/)覆盖三种任务；[推理报告](reports/inference/2026-10-31-windows-x86_64/)覆盖编译进代码的模型。三条 GPU 路径已[认证](reports/gpu/)，模型包加载器经过 530 万次输入的[模糊测试](reports/fuzz/)，没有崩溃。
树模型在 [100 万行](reports/training/2026-11-01-wsl-linux-x86_64/#a-million-rows)上端到端训练 15 秒，其中提升轮次只占 1.2 秒，并且在 [Windows 和 Linux 上得到同一个模型](reports/training/2026-11-01-wsl-linux-x86_64/#windows)。

尚未完成的部分（有的是有意为之，有的是缺少硬件）：

- **GPU**：需要单独构建。GPU 路径只在实际运行过的硬件上认证（Windows 上的 RTX 5090 和 AMD 核显，见 [reports/gpu](reports/gpu/)）；CUDA 用 TF32 训练，必须显式声明（`execution.precision = "tf32"`），因为矩阵乘法库没有 fp32 开关。请求不存在的 GPU 会报错，绝不会静默回退。
- **平台**：在 Linux x86_64 上认证，上面的验收运行就在该平台上完成。完整测试套件也在 Windows x86_64 上通过，并在 CI 的 macOS（Apple Silicon）上通过；按 0.5 版的设计，这两者都报告为“未认证”。Linux arm64 和 macOS Intel 二进制只构建、未测试。
- **任务**：单表上的二分类、多分类和回归，支持分层、按实体（`--group`）和按时间（`--time`）切分。不支持排序、生存分析和多表数据。
- **导入**：XGBoost（逐位一致）和 LightGBM（在报告的误差界内）的数值特征梯度提升树。某字段的切分把缺失值两边都送时，该字段拒收缺失值，因为格式里还没有每个切分自带的缺失方向；类别切分会被拒绝。
- **macOS**：只由 CI 的 Apple Silicon runner 检查，还没有人在 Mac 上手动运行过 Tabsmith。报告里 Linux 上的结果来自开发机上的 WSL。
- **用户**：还没有正式的用户研究——非常欢迎反馈和 issue。

[实施待办](docs/implementation-backlog.md)列出了每个计划条目的状态。

## 参与贡献

附带复现步骤的问题报告、测试和谨慎的修复最有价值。[贡献指南](CONTRIBUTING.md#中文)写明了基本规则，以及如何在本地跑完 CI
的全部检查。问题和想法欢迎提到 [issues](https://github.com/NatMartini/Tabsmith/issues)。

## 文档

[技术报告](docs/technical-report.md) · [设计决策](docs/design-decisions.md) ·
[架构](docs/architecture.md) · [配置](docs/configuration.md) · [模型包格式](docs/bundle-format.md) · [导入模型](docs/import.md) ·
[错误](docs/errors.md) · [命令一览](crates/tabsmith-cli/README.md#命令一览) · [安全](SECURITY.md) · [扩展走查（LLM 任务）](docs/extension-walkthrough-llm.md) ·
[贡献指南](CONTRIBUTING.md) · [更新日志](CHANGELOG.md) · [报告](reports/)

## 许可

可在 [Apache License 2.0](LICENSE-APACHE) 或 [MIT license](LICENSE-MIT) 中任选其一。附带的样例数据生成器产生的是合成数据（CC0）。
