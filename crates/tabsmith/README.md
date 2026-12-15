# tabsmith

Compile a gradient-boosted model from XGBoost or LightGBM into your Rust code: `no_std`, no
allocation, XGBoost's margins bit for bit, output bounds computed by the compiler, and proofs
for the Kani model checker when you ask for them.

## Three steps

Save the model in Python, where you trained it:

```python
booster.save_model("model.json")   # XGBoost: JSON (not the binary .ubj)
booster.save_model("model.txt")    # LightGBM: text
```

Turn it into a bundle with the `tabsmith` command, from a
[release binary](https://github.com/NatMartini/Tabsmith/releases) or
`cargo install tabsmith-cli --locked`. Run it in your crate's folder:

```sh
tabsmith import model.json --out bundles/xgb --target defect --labels ok,defect
```

It prints how close the bundle is to the library, and which fields refuse missing values.
Then add this crate and compile the bundle into your code:

```sh
cargo add tabsmith
```

```rust
tabsmith::model!(defects, "bundles/xgb");   // relative to Cargo.toml; verified while your crate compiles

fn main() -> Result<(), tabsmith::embedded::InputError> {
    let reading = defects::Input { temp_mean: Some(71.4), ..defects::EXAMPLES[0] };
    let p = defects::predict(&reading)?;
    let margin = defects::outputs(&defects::features(&reading)?)[0];   // XGBoost's margin, to the last bit
    println!("{} (p = {:.3}, margin {margin})", p.label, p.probability);
    Ok(())
}
```

`defects` is a module of plain Rust: an `Input` with one typed field per input of the model (a
misspelled name does not compile), `predict` and its stages `features`, `outputs` and `decode`,
the trees as constants, and what the compiler knows about the model. `tabsmith` is the only
dependency it needs.

## What you get

- **XGBoost's margins, bit for bit.** `outputs` gives what XGBoost's
  `predict(…, output_margin=True)` gives, to the last bit, for every input it accepts, as XGBoost computes
  it on Linux. A binary model's starting margin goes through the C library's `logf`, which the
  Windows C runtime rounds differently on some inputs. So XGBoost on Windows, or with another C
  library (macOS was not measured), can start such a model one ulp away; the bundle keeps
  Linux's margin on every platform
  ([details](https://github.com/NatMartini/Tabsmith/blob/main/docs/import.md#how-close-the-bundle-is)).
  The probability is computed from that margin in f64, where XGBoost uses f32, so the two can
  differ by a few units in the 8th digit.
- **LightGBM within a bound.** Its leaves are f64 and the bundle's are f32, so its raw scores
  agree within a bound that `tabsmith import` computes and prints, for inputs that are f32 values.
- **`no_std`, no allocation.** The weights and trees are constants, and `predict` is a
  `const fn`. [examples/embedded-predict](https://github.com/NatMartini/Tabsmith/tree/main/examples/embedded-predict)
  compiles an imported XGBoost model with `tabsmith::model!` and `kani`, and CI builds it for a
  Cortex-M4F microcontroller and for WebAssembly and runs its proofs.
- **Output bounds at compile time.** `OUTPUT_BOUNDS` bounds the raw outputs over every possible
  input, and `PROBABILITY_BOUNDS` (binary) or `VALUE_BOUNDS` (regression) the prediction; rustc
  computes them. `output_bounds(&lo, &hi)` bounds a box of feature values, and
  `rule(conditions => claim)` makes a claim about a region of inputs a compile error unless it
  holds.
- **Kani proofs on request.** `tabsmith::model!(defects, "bundles/xgb", kani)` adds proofs that
  `cargo kani` checks with the [Kani](https://github.com/model-checking/kani) model checker: that
  prediction never panics, that each tree's code gives the bits of the runtime's walk through its
  arrays, and that each tree stays within its part of the bounds, for every input. The order in
  which the trees are added up is tested, not proved, and nothing is proved about
  `PROBABILITY_BOUNDS`. A walk proof grows with the whole ensemble:
  per tree, about 7 s and 1.3 GB at 854 nodes and 32 s and 5.7 GB at 3,610. No model above
  3,610 nodes has been proved yet. By the measured trend
  ([reports/kani](https://github.com/NatMartini/Tabsmith/tree/main/reports/kani/2026-11-05-wsl-linux-x86_64)),
  each walk proof of a model of 300 trees and 28,240 nodes would take about 4 minutes and over
  40 GB of memory, about 20 hours in all. `cargo kani --harness` splits the time, not the memory
  of one proof. Kani does not run on Windows. Declare the cfg in your
  Cargo.toml: `unexpected_cfgs = { level = "warn", check-cfg = ["cfg(kani)"] }` under
  `[lints.rust]`.

Categorical splits, `dart`, `gblinear`, random forests and the binary `.ubj` format are refused,
among others, each with its reason. A field whose splits send a missing value left at some and
right at others refuses missing values.
[docs/import.md](https://github.com/NatMartini/Tabsmith/blob/main/docs/import.md) has the full
list and the details.

`tabsmith::model!` takes the same arguments and options as `tabsmith_macros::model!`, whose
[documentation](https://docs.rs/tabsmith-macros) describes the generated module in full. It also
compiles bundles that the `tabsmith` command trained from a CSV file, without Python
([tabsmith-cli](https://crates.io/crates/tabsmith-cli)).

## Loading bundles at run time

With the `runtime` feature, `tabsmith::runtime` is
[tabsmith-runtime](https://docs.rs/tabsmith-runtime): it loads and verifies a bundle while the
program runs, with the standard library, and predicts the same bits as the compiled module.

```toml
[dependencies]
tabsmith = { version = "0.5", features = ["runtime"] }
```

```rust
use tabsmith::runtime::{LoadOptions, Predictor, Record};

// Checks every file's SHA-256, the format versions and the bundle's consistency.
let model = Predictor::load("bundles/xgb", LoadOptions::cpu())?;
let p = model.predict_one(&Record::from_json(&row)?)?;   // `row`: a JSON object with every input field
println!("{} (p = {:.3?})", p.label, p.probability());
```

The [repository](https://github.com/NatMartini/Tabsmith) has the documentation: the
[technical report](https://github.com/NatMartini/Tabsmith/blob/main/docs/technical-report.md),
the [bundle format](https://github.com/NatMartini/Tabsmith/blob/main/docs/bundle-format.md) and
the measured reports.

Minimum supported Rust version: 1.88.

## 中文

把 XGBoost 或 LightGBM 训练的梯度提升模型编译进 Rust 代码：支持 `no_std`、不分配内存，与 Linux 上 XGBoost 的 margin
逐位一致（Windows 上的 XGBoost 用的是 Windows C 运行时的 `logf`，二分类模型的起点可能差一个 ulp），输出的上下界由编译器算出，需要时还可以附带 Kani 模型检查器的证明。三步：在 Python 里用
`booster.save_model("model.json")`（XGBoost，JSON 格式）或 `booster.save_model("model.txt")`（LightGBM，文本格式）保存模型；
用 `tabsmith` 命令（GitHub Release 里的预编译版本，或 `cargo install tabsmith-cli --locked`）运行
`tabsmith import model.json --out bundles/xgb --target defect --labels ok,defect`；然后 `cargo add tabsmith`，
在代码里写 `tabsmith::model!(defects, "bundles/xgb")`。LightGBM 的叶子是 f64、模型包里是 f32，原始得分在导入时报告的误差界内。
`model!` 的参数和选项与 `tabsmith_macros::model!` 完全相同（`kani`、`tree_code` 或 `tree_arrays`、`rule(…)`），
应用只需要依赖 `tabsmith` 这一个 crate。打开 `runtime` 特性后，`tabsmith::runtime` 就是 tabsmith-runtime，在程序运行时加载并校验模型包，
预测结果与编译进代码的模块逐位相同。

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
