<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
  <img src="docs/assets/logo-light.svg" alt="Tabsmith logo: a small table on an anvil" width="112">
</picture>

# Tabsmith

**Compile an XGBoost or LightGBM model into your Rust code: `no_std`, no allocation, XGBoost's margins bit for bit.**

No model yet? [Train one from a CSV](#train-a-model-from-a-csv), without Python.

[![CI](https://github.com/NatMartini/Tabsmith/actions/workflows/ci.yml/badge.svg)](https://github.com/NatMartini/Tabsmith/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/NatMartini/Tabsmith?include_prereleases)](https://github.com/NatMartini/Tabsmith/releases)
[![crates.io](https://img.shields.io/crates/v/tabsmith.svg)](https://crates.io/crates/tabsmith)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![Rust 1.88+ for the libraries](https://img.shields.io/badge/rust%20%28libraries%29-1.88%2B-orange.svg)](#install)

[中文说明](README.zh-CN.md) · [Quick start](#quick-start) · [Install](#install) · [Train](#train-a-model-from-a-csv) · [Ship it](#ship-it-four-ways) · [Check it](#check-what-the-model-does) · [Import](#bring-a-model-from-xgboost-or-lightgbm) · [Tabsmith vs Python](#tabsmith-vs-python) · [Docs](#documentation)

</div>

`tabsmith import` turns a gradient-boosted model from XGBoost or LightGBM into a bundle, and
`tabsmith::model!` compiles the bundle into your crate as plain Rust: typed inputs, the trees as
constants, no allocation and no `std`, down to a microcontroller. While your crate compiles, the
compiler checks the model against the bundle's examples and bounds its outputs over every
possible input, and the Kani model checker can prove that prediction never panics and that each
tree stays within its part of the bounds.

## Quick start

Save the model in Python, where you trained it:

```python
booster.save_model("model.json")   # XGBoost: JSON (not the binary .ubj)
booster.save_model("model.txt")    # LightGBM: text
```

In your crate's folder, turn it into a bundle with the [`tabsmith` command](#install), and add
the library:

```sh
tabsmith import model.json --out bundles/xgb --target defect --labels ok,defect
#   imported XGBoost 3.4.1 (binary:logistic; 300 trees, 28240 nodes, 15 features) as bundle b-… at bundles/xgb
#   outputs: the library's margins, bit for bit, for every input it accepts (inputs are rounded to f32 as it rounds them)
#   missing values: refused in humidity, voltage_drop (their splits send one both ways); accepted in the other 13 fields
#   self-check: passed (5 examples)
cargo add tabsmith
```

Compile the bundle into your code, and predict:

```rust
tabsmith::model!(defects, "bundles/xgb");   // read and verified while your crate compiles

fn main() -> Result<(), tabsmith::embedded::InputError> {
    let reading = defects::Input {
        temp_mean: Some(71.4),    // one typed field per input: a misspelled name does not compile
        vibration_rms: Some(1.42),
        ..defects::EXAMPLES[0]    // the other 13 fields, from one of the bundle's examples
    };
    let p = defects::predict(&reading)?;
    let margin = defects::outputs(&defects::features(&reading)?)[0];   // XGBoost's margin, to the last bit
    println!("{} (p = {:.3}, margin {margin})", p.label, p.probability);
    Ok(())
}
```

What you get:

- **Plain Rust.** `defects` is a module: a typed `Input`, a `predict` that is a `const fn`, and the
  trees as constants. Prediction needs no `std` and allocates nothing:
  [examples/embedded-predict](examples/embedded-predict) compiles an imported XGBoost model this
  way, with `kani`, and CI builds it for a Cortex-M4F microcontroller and for WebAssembly and runs
  its proofs.
- **XGBoost's margins, bit for bit.** `defects::outputs` gives what `predict(…, output_margin=True)`
  gives, to the last bit, for every input it accepts, as XGBoost computes it on Linux. A binary model's
  starting margin goes through the C library's `logf`, which the Windows C runtime rounds
  differently on some inputs. So XGBoost on Windows, or with another C library (macOS was not
  measured), can start such a model one ulp away; the bundle keeps Linux's margin on every
  platform ([below](#bring-a-model-from-xgboost-or-lightgbm)). On 100,000 rows each of models
  with 300 and 1,200 trees, every row the bundle accepted got the margin XGBoost computed on
  Linux ([reports/import](reports/import/2026-11-06-windows-x86_64/)). The probability is computed
  from that margin in f64, where XGBoost uses f32, so the two can differ by a few units in the
  8th digit.
- **Bounds and proofs.** The compiler replays the bundle's examples and computes
  `defects::OUTPUT_BOUNDS`, the margin's bounds over every possible input; `rule(…)` makes a claim
  about a region of inputs a compile-time check ([below](#check-what-the-model-does)). The `kani`
  option, `tabsmith::model!(defects, "bundles/xgb", kani)`, generates proofs that `cargo kani`
  checks with the [Kani](https://github.com/model-checking/kani) model checker: that prediction
  never panics, that each tree's code is the runtime's walk, and that each tree stays within its
  part of the bounds, for every input. That the trees' sum stays within the bounds rests on three
  lemmas, proved on their own, and on the order of the additions, which is tested, not proved.
  Nothing is proved about the probability's bounds
  ([what the proofs cover](docs/technical-report.md#8-limitations-and-future-work)).

Its limits:

- **LightGBM within a bound.** Its leaves are f64 and the bundle's f32, so its raw scores come
  within a bound the import computes and prints (2.3e-5 for a binary model of 300 trees, where
  7e-7 was measured), for inputs that are f32 values. Its monotone constraints are not carried
  into the bundle.
- **Refused, with the reason:** categorical splits, `dart`, `gblinear`, random forests, outputs
  through another link (such as `reg:logistic`), ranking and the binary `.ubj` format, among
  others ([the full list](docs/import.md#what-it-imports)). A field whose splits send a missing
  value left at some and right at others refuses missing values
  ([why](docs/import.md#missing-values)). Next, in 0.6: each split's own missing-value direction,
  as XGBoost and LightGBM route it; then categorical splits.
- **IEEE 754 arithmetic is assumed, subnormal numbers included.** A compiled model's
  `self_check()` compares the bundle's examples bit for bit on the device, but it tests those
  examples, not the floating-point unit: a processor that flushes subnormals to zero can pass it
  and still predict other inputs differently.
- **Proofs grow with the model.** A range proof takes seconds at any size, but a walk proof grows
  with the whole ensemble: per tree, about 7 s and 1.3 GB for an ensemble of 854 nodes, and 32 s
  and 5.7 GB for one of 3,610. No model above 3,610 nodes has been proved yet. By the measured
  trend ([reports/kani](reports/kani/2026-11-05-wsl-linux-x86_64/)), each walk proof of the
  28,240-node model above would take about 4 minutes and over 40 GB of memory, about 20 hours
  for its 300 trees. `cargo kani --harness` splits the time, not the memory of one proof. Kani
  does not run on Windows ([technical report](docs/technical-report.md#8-limitations-and-future-work)).

## Install

The library, for your Rust code (Rust 1.88+):

```sh
cargo add tabsmith                      # tabsmith::model!: a bundle compiled into your code (no_std, no allocation)
cargo add tabsmith --features runtime   # and tabsmith::runtime: bundles loaded while the program runs
```

The `tabsmith` command, which imports, trains, predicts, serves and audits. Prebuilt binaries
(Linux x86_64/arm64, macOS Intel/Apple Silicon, Windows):

```sh
# Linux / macOS
curl -fsSL https://github.com/NatMartini/Tabsmith/releases/latest/download/install.sh | sh
# Windows (PowerShell)
irm https://github.com/NatMartini/Tabsmith/releases/latest/download/install.ps1 | iex
```

With Cargo (Rust 1.95+):

```sh
cargo install tabsmith-cli          # builds the `tabsmith` binary
cargo binstall tabsmith-cli         # or download the prebuilt one
```

From source:

```sh
git clone https://github.com/NatMartini/Tabsmith tabsmith && cd tabsmith
cargo install --path crates/tabsmith-cli --locked
```

## Train a model from a CSV

No model yet? `tabsmith train` makes one from a CSV or Parquet file, without Python. The bundle
it builds ships the same ways as an imported one:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pipeline-dark.svg">
  <img src="docs/assets/pipeline-light.svg" alt="A CSV or Parquet file goes into tabsmith train, which splits with leakage checks, preprocesses on training rows, trains linear, MLP and GBDT models, chooses on validation and tests once. The result is a verified bundle that ships four ways: in a Rust application with tabsmith-runtime, compiled into your code with model!, in a web page as WebAssembly, or as an HTTP service with tabsmith serve.">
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

$ tabsmith predict --input new.csv --keep unit_id   # CSV of predictions
$ tabsmith serve                                    # HTTP API on :8080
```

*(Real output of the commands below, abridged: progress lines and some table
columns are left out. Full output in the [acceptance report](reports/implementation-acceptance.md#one-command-tabsmith-train).)*

Tabsmith turns a CSV or Parquet file into a **tested, self-contained model bundle**
that any Rust program can load with a small dependency, `tabsmith-runtime`.
It covers the whole job, not just the model: it splits the data, by entity or by time if you ask,
learns the preprocessing from the training rows only, trains a linear baseline, a small
neural network and gradient-boosted trees, compares them fairly, uses the test set
once, and packages the winner with its preprocessing, schema and evidence. When new data arrives,
it retrains and tells you whether the new model beats the one you shipped,
on rows neither of them has seen.

Release 0.5 does **tabular binary classification, multiclass classification and
regression** (churn, defect, fraud, failure mode, remaining life, …). It trains on the
CPU, and optionally the neural networks on a GPU (Vulkan, CUDA). The runtime also
runs in a web page, compiled to WebAssembly, and a model can be compiled into your Rust
code, down to a microcontroller without the standard library. A model trained by XGBoost or
LightGBM can be [imported](#bring-a-model-from-xgboost-or-lightgbm) and shipped the same ways,
with XGBoost's margins bit for bit. See [status](#status) for what is not done
yet, and the [design decisions](docs/design-decisions.md) and
[technical report](docs/technical-report.md) for why it is built this way.

No data at hand? Generate a realistic synthetic dataset (CC0) and train on it:

```sh
tabsmith sample-data machines.csv                       # 10,000 rows, target `defect`
tabsmith train machines.csv --target defect --group device_id
tabsmith sample-data new.csv --rows 200 --seed 7       # some new rows
tabsmith predict --input new.csv --keep unit_id --output predictions.csv
tabsmith report                                         # HTML report in .tabsmith/reports/
```

`--group device_id` keeps all rows of one device in the same split (use it for
customers, patients, devices — anything with repeated rows). If every row has a
unique key, pass `--id <column>` instead.

Other tasks work the same way; `--task` picks the recipe:

```sh
tabsmith sample-data modes.csv --task multiclass        # target `failure_mode`: none, bearing, overheat, seal
tabsmith train modes.csv --target failure_mode --group device_id --task multiclass
tabsmith sample-data hours.csv --task regression        # target `remaining_hours`
tabsmith train hours.csv --target remaining_hours --group device_id --task regression
```

## Why Tabsmith

- **Takes the models you already have.** `tabsmith import` turns an XGBoost or LightGBM model into a bundle: XGBoost's margins bit for bit, LightGBM's raw scores within a bound it reports. A model trained in Python then ships, compiles and is audited like one Tabsmith trained ([below](#bring-a-model-from-xgboost-or-lightgbm)).
- **Compiles the model into your code.** `tabsmith::model!` turns a bundle into Rust code while your crate builds: typed inputs, no allocation, no `std`, and the same bits as the runtime on every platform. In the embedded example, the Kani model checker proves that prediction never panics, for every possible input, and that each compiled tree gives the runtime's bits and stays within its part of the bounds on every input ([below](#compiled-into-your-code)).
- **Proves what it does, or shows where it does not.** `tabsmith audit` checks a rule such as "nobody under 25 without capital income is predicted rich with 99 % confidence" for every input of its region: a proof, or an input that breaks it, predicted like any other. Exact for trees; a compiled model can carry rules the compiler checks ([below](#check-what-the-model-does)).
- **Ship without Python.** Your application depends on `tabsmith-runtime` only (no Burn, no Polars, no Python). The example app is a 1.9 MB binary.
- **Fast where it matters in production.** Single-record prediction in microseconds, about a millisecond from process start to first prediction, about 12 MB of memory ([numbers below](#tabsmith-vs-python)).
- **One command, safe defaults.** `tabsmith train data.csv --target y` does split → preprocess → train three models → compare on validation → test once → bundle. Every step is recorded and reproducible.
- **Trains close to LightGBM's speed, in safe Rust, with exact arithmetic.** The trees add integers on workers that spin, so threads and optimisations cannot change a byte of the model. On Covertype's 581,012 rows: 8.0 s, against 6.3 s for LightGBM and 12.2 s for XGBoost, on the same machine, rows and settings, at accuracy 0.8985, 0.8903 and 0.8546; on smaller data LightGBM stays 1.5 to 1.8 times as fast ([measured](reports/training/2026-11-01-wsl-linux-x86_64/)).
- **Same quality as scikit-learn.** Preprocessing matches scikit-learn's to about 2e-7, the linear model lands within about 0.1 % of scikit-learn's optimum of the same objective, and metrics match to 1e-12 ([measured](reports/implementation-acceptance.md#reference-check-against-scikit-learn); CI guards 1e-5, 1 % and 1e-12 with [frozen goldens](fixtures/reference/)).
- **Deterministic, to the bit.** Same data and settings, same weights: an interrupted run resumes to exactly the weights of an uninterrupted one, on the CPU and on certified GPUs ([why that took work on GPUs](docs/design-decisions.md#d5-determinism-is-a-contract)). The trees are the same on every operating system and any number of threads, because their histograms are sums of integers ([why](docs/design-decisions.md#d15-the-trees-add-integers-on-workers-that-spin)): CI compares their bytes on Linux, macOS and Windows, and [the report](reports/training/2026-11-01-wsl-linux-x86_64/#windows) shows the same weights on Windows and Linux at 1 to 16 threads.
- **Mistakes are hard to make.** Preprocessing fitted on training rows only, one use of the test set per data version, splits by entity (`--group`) or by time (`--time`), a stop when an integer column named like an id (`*_id`) repeats its values and no group is given, refusal instead of silent fallback, integrity-checked bundles, and errors that say what to do next. It does not catch every leak: identical rows are split like any others, and an entity it does not recognise is split row by row unless you name its column.
- **Says what it knows.** A bundle Tabsmith trains carries a conformal calibration, so each prediction comes with an interval or a prediction set at a stated coverage, and the permutation importance of its inputs. Trees can be trained under monotone constraints, which the bundle loader and the compiler both verify. `tabsmith serve` reports input drift against the training statistics. An imported bundle carries neither calibration nor importance and has no training statistics, so `serve` reports no drift for it.
- **Updates you can trust.** New data → new runs; the old bundle is scored on the same unseen rows; applications swap bundles only after the new one passes its self-check, and can roll back.

## Ship it four ways

| Ship the bundle | With | What runs the model |
|---|---|---|
| [In your Rust application](#in-your-rust-application) | `Predictor::load` | `tabsmith-runtime`, a small dependency: no Burn, no Polars, no Python |
| [Compiled into your code](#compiled-into-your-code) | `tabsmith::model!` | generated Rust code on `tabsmith-embedded`: `no_std`, no allocation |
| [In a web page](#in-a-web-page) | the runtime compiled to WebAssembly | the browser tab; nothing is uploaded |
| [As an HTTP service](#as-an-http-service) | `tabsmith serve` | the `tabsmith` binary, JSON over HTTP |

### In your Rust application

```toml
[dependencies]
tabsmith-runtime = "0.5"
```

```rust
use tabsmith_runtime::{LoadOptions, Predictor, Record};

fn main() -> Result<(), tabsmith_runtime::TabsmithError> {
    // The bundle `tabsmith train` printed (Train a model from a CSV: the machine-defect sample data).
    let model = Predictor::load("bundles/run-002", LoadOptions::cpu())?;
    let reading = Record::new()
        .with("line", "B")
        .with("shift", "night")
        .with("supplier", "S3")
        .with("hours_in_service", 12_000)
        .with("temp_mean", 71.4)
        .with("vibration_rms", 1.42)
        .with("calibration_offset", None::<f64>) // missing values are imputed as in training
        /* … every other field the model uses … */;
    let p = model.predict_one(&reading)?;
    println!("{} (p = {:.3})", p.label, p.probability().unwrap_or_default());
    Ok(())
}
```

Every field the model uses is required (`None` marks a missing value; see the
bundle's `input.schema.json`), and `examples/input.json` holds complete records.
A prediction follows the bundle's task: `probability()` for classifiers,
`probabilities()` for every class of a multiclass model, `value()` for a regression.
With `cargo add tabsmith --features runtime`, the same API is `tabsmith::runtime`.

Or predict from your own `#[derive(Serialize)]` struct with `predict_serialize`.
Errors carry a code, the field, what was expected and what to do next; `{:?}` prints
the full report. Hot-swapping a model in a running service: `PredictorHandle::try_update`
switches only after the new bundle loads and passes its self-check (and refuses a
changed input/output contract unless you allow it); `rollback_to` goes back.
See [examples/predict-app](examples/predict-app).

### Compiled into your code

With `tabsmith::model!` (`cargo add tabsmith`; the macro comes from
[`tabsmith-macros`](crates/tabsmith-macros)), the bundle becomes Rust code while your crate
builds. There is no file to load, nothing is allocated, and the standard library is not
needed:

```rust
tabsmith::model!(defects, "bundles/run-003");   // verified at compile time

let reading = defects::Input {
    line: Some(defects::Line::B),       // a misspelled field or category does not compile
    hours_in_service: Some(12_000.0),   // None is imputed as in training
    ..defects::EXAMPLES[0]
};
let p = defects::predict(&reading)?;
```

A network calls the runtime's own kernels. Each tree becomes a function of nested `if`s
with the same arithmetic:

```rust
const fn tree_0(x: &[f32; N_FEATURES]) -> f32 {
    if x[24] <= 0.2705937f32 {
        if x[23] <= 1.4444073f32 { /* ... */ } else { /* ... */ }
    } else {
        if x[21] <= -0.09460988f32 { /* ... */ } else { /* ... */ }
    }
}
```

So the generated code predicts the same bits as `tabsmith-runtime` on every platform. Tests
check this on nine bundles with thousands of random records each, and on every split at
its exact threshold, and CI runs them on Linux, macOS and Windows. A prediction is 12–57×
faster than the runtime's from a `Record` (0.06–0.33 µs on a desktop CPU). Compared with
walking the trees' arrays, code is 2–2.8× faster on real models and takes a third less
flash on a microcontroller ([reports/inference](reports/inference/2026-10-31-windows-x86_64/)).

The compiler can run the model too. `predict` is a `const fn` for every kind of model, and
so is every kernel it calls, `exp` included: a port of libm's, with libm's bits for all
2^32 `f32` inputs. While your crate compiles, the compiler predicts the bundle's examples
and must get the runtime's bits, or the crate does not compile; your own constants can be
predictions too ([reports/const](reports/const/2026-11-06-windows-x86_64/)):

```rust
const RISK: f64 = match defects::predict(&READING) {
    Ok(p) => p.probability,
    Err(_) => panic!("a reading the model refuses"),   // a compile error, not a crash
};
```
[examples/embedded-predict](examples/embedded-predict) compiles two bundles Tabsmith trained and
one imported from XGBoost, and builds for a Cortex-M4F microcontroller. Its
`power_on_self_test` replays the bundles' examples: CI runs it on its own machines and only
builds for the microcontroller, where it has not run yet. The Kani model checker proves that
its prediction never panics, for every possible input, that each tree's code gives the same
bits as the runtime's walk for every input, and that each tree stays within its part of the
bounds for every box ([reports/kani](reports/kani/2026-11-05-wsl-linux-x86_64/)).

### In a web page

The same runtime, unchanged, compiled to WebAssembly: [examples/wasm-predict](examples/wasm-predict)
loads a bundle in the browser, verifies every file's SHA-256, replays its self-check,
builds a form from the input schema and predicts in microseconds. Nothing is uploaded.
Try it at <https://natmartini.github.io/Tabsmith/> (built by the
[Pages workflow](.github/workflows/pages.yml); the page is live once GitHub Pages is
enabled for the repository).

### As an HTTP service

```sh
tabsmith serve --port 8080              # the newest evaluated bundle, or --bundle <dir>
curl -s localhost:8080/predict --data-binary @bundles/run-002/examples/input.json
# {"bundle_id":"b-…","predictions":[{"is_positive":true,"label":"1","prediction_set":["0","1"],"probability":0.5369…},…]}
```

Endpoints: `POST /predict` (one record, an array, or `{"records": [...]}`),
`GET /schema`, `GET /health`, `GET /stats` (the inputs seen since the bundle was loaded
against the training statistics it carries: standardised means and spreads per numeric
field, unseen categories per categorical field, and the fields that drifted; an imported
bundle has no training statistics, so for it `/stats` counts the inputs and gives their raw
means and spreads, reports no drift, and says so in a note), and
`POST /reload` with `--allow-reload` (bundles in the served bundle's folder only). The
server has no authentication or timeouts and listens on `127.0.0.1` by default; see
[SECURITY.md](SECURITY.md) before exposing it.

## Check what the model does

A test tries the rows it has. `tabsmith audit` decides a rule for every input of a region:

```sh
tabsmith audit --rule 'age in 17..=25, capital_gain == 0, capital_loss == 0 => probability <= 0.99'
#   holds: a proof of 338266 boxes, checked again (676531 boxes visited, 7.91 s)
tabsmith audit --rule '_ within 3 sd => value <= 600000'
#   fails: value 695384.6 for the input {"households": 499, "housing_median_age": 28, "latitude": 32.84, ...}
tabsmith audit --stability 0.05 --input people.csv
#   record 10: ">50K" can change to label "<=50K", probability 0.074357: capital_gain 0 → 1, capital_loss 0 → 1
```

A rule is `conditions => claim`. A condition limits a field (`age in 17..=25`, `hours <= 20`,
`workclass in ["Private", "State-gov"]`, `temp within 2 sd`, or `_ within 3 sd` for every other
number); the claim limits the probability, the label or the value. The search cuts the region
into boxes of feature values, keeping each category one-hot, until every box's bounds settle the
claim or it finds an input where the claim fails. For trees it is exact; for networks, interval
bounds prove and predicted points refute. A counterexample is a record that `predict_one`
predicts, reported only if that prediction breaks the rule; a proof is checked again before it
is reported. The budget counts boxes, so every machine gives the same answer.

"Every input" means every input the model accepts. On California Housing, a gradient-boosted
model whose training targets stop at $500,001 predicts $695,384 for a district whose numbers are
each within 3 standard deviations of the training means, in a combination no census has. On
Adult, 15 of 60 people predicted over $50K drop to 2 to 20 % when their capital gain and capital
loss go from $0 to $1 (for 7 of them nothing else changes; nobody in the data has both): the trees split at "capital gain ≤ 0", so $1 counts as a capital gain,
and the people with small ones in training earned less ([reports/rules](reports/rules/2026-11-06-windows-x86_64/)).

A compiled model can carry rules, and the compiler checks them:

```rust
tabsmith::model!(defects, "bundles/run-003",
    rule(hours_in_service in 0..=1000, _ within 2 sd => probability <= 0.82),
);
```

The macro audits each rule while the crate compiles. A rule that fails is a compile error with
an input that breaks it; a rule that holds comes with its proof, which the compiler walks again
with the module's own bounds, in its own floating point
([design decision D18](docs/design-decisions.md#d18-rules-are-proved-over-regions-with-categories-kept-one-hot)).

## Bring a model from XGBoost or LightGBM

A gradient-boosted model trained in Python becomes a bundle, as in the
[quick start](#quick-start), and everything above works on it: `predict`, `serve`, `model!`,
the web page and `audit`, with the limits given below. `--labels`,
`--features`, `--target` and `--threshold` name what the model file does not
([docs/import.md](docs/import.md)).

The bundle does XGBoost's arithmetic, not an approximation of it. XGBoost sends `x < s` left and
Tabsmith `x <= t`, so `t` is the f32 just below `s`; the leaves are added in f32, in XGBoost's
order, from its starting margin. A binary model starts from `-logf(1/p - 1)`, and C libraries
round `logf` differently (glibc and the Windows CRT disagree on 501,924 f32 inputs), so XGBoost
on Windows can start such a model one ulp away from XGBoost on Linux. The import carries
glibc's `logf`, ported to Rust and equal to glibc on every positive f32, so a bundle starts from
Linux's margin on every platform. On 100,000 rows each of models with 300 and 1,200 trees, every
row the bundles accepted got the margin XGBoost computed on Linux, to the last bit; with a
correctly rounded `logf`, 1,498 of 12,000 margins of
models whose base score lands on such an input would have been one ulp off. LightGBM keeps its
leaves in f64; the bundle holds the nearest f32, and its raw scores come within a bound the
import reports (2.3e-5 on a binary model of 300 trees, 7e-7 measured) for inputs that are f32
values ([reports/import](reports/import/2026-11-06-windows-x86_64/)).

Each split sends a missing value one way. When one value goes that way at every split on its
field, the import imputes it and stays exact; when the splits disagree, which is usual for fields
that had missing values in training, the field refuses missing values rather than predict
differently from the library. Categorical splits, other links, random forests and dart are
refused with the reason ([docs/import.md](docs/import.md)). An imported bundle carries no
training statistics, so `audit` and `rule(…)` take ranges such as `temp_mean in 20..=80`, not
`within k sd`, `--stability` is refused, and `serve`'s `GET /stats` gives the inputs' raw means
and spreads but reports no drift. It carries no conformal calibration either, so its
predictions come without intervals or prediction sets.

## When new data arrives

Append to (or replace) the file and run `tabsmith train` again:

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

*(Abridged output of the [acceptance run](reports/implementation-acceptance.md#one-command-tabsmith-train),
after 3,000 rows from a shifted distribution were appended; your run ids may differ.)*
Here the shipped model is still slightly better on the same unseen rows, and the
difference is within the noise, so you can keep serving it. Run `tabsmith train`
again on unchanged data and it keeps the existing bundle instead of building a copy.

`predict` warns about categories the model has never seen (a new month, product or code).

## Tabsmith vs Python

The same task done with the standard Python stack (pandas + scikit-learn
`ColumnTransformer` + `LogisticRegression` / `MLPClassifier` /
`HistGradientBoostingClassifier`), on the same rows, split, features and training
settings, same machine. Reproduce with [`tools/bench/bench.py`](tools/bench/bench.py);
full results and logs in [reports/benchmarks](reports/benchmarks/2026-11-01-wsl-linux-x86_64/).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench-dark.svg">
  <img src="docs/assets/bench-light.svg" alt="Tabsmith's small MLP against scikit-learn's MLPClassifier, lower is better: cold start 1 ms against 770 ms, one prediction in an app 2.9 µs against 2.4 ms, peak memory 12 MB against 162 MB, and the application ships 1.9 MB against a 354 MB Python environment.">
</picture>

*The small MLP against scikit-learn's `MLPClassifier`; each row has its own linear scale.
All three pairs of models are in the table below. The chart is drawn from the report's
`results.json` by [`tools/readme_assets.py`](tools/readme_assets.py).*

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

What the table says: quality is on par. The trees match `HistGradientBoostingClassifier`
(ROC AUC 0.8220 against 0.8172), and the small MLP did better than `MLPClassifier` here.
Tabsmith trains each candidate in a fraction of a second. scikit-learn's lbfgs fits the
linear model a little faster than Tabsmith's minibatch Adam, and `HistGradientBoosting`
spends most of its time here on the class weights both sides use (a separate fit took
3.3 s with them and 0.13 s without). Tabsmith's trees run on up to 12 threads, and their
histograms are sums of integers, so the result is the same on any number of threads.
The difference is in **shipping the model**:
- single-record prediction in an application takes about 3 µs instead of 2–3 ms;
- a batch of records runs at 2.7–4.7 million rows per second instead of 0.2–0.4 million, on up
  to 16 threads from 4,096 rows on, with the same predictions as on one thread;
- a new process predicts after 1 ms instead of 0.7–0.8 s, in 12 MB instead of 160 MB;
- the application is a 1.9 MB binary instead of a 354 MB Python environment.

On three public datasets (UCI Adult, California Housing, UCI Covertype), every
candidate matches its scikit-learn equivalent on the same rows and split to within the
noise of the test split ([reports/datasets](reports/datasets/2026-10-31-windows-x86_64/)).
The trees train faster than XGBoost and slower than LightGBM, close to it on the largest data,
each at its best thread count, on one machine and the same rows and settings
([reports/training](reports/training/2026-11-01-wsl-linux-x86_64/)):

| Training the trees (WSL, seconds) | Tabsmith 0.3 | Tabsmith 0.4 | LightGBM | XGBoost |
|---|---|---|---|---|
| California, 334 rounds | 0.22 | 0.15 | 0.10 | 0.36 |
| Adult, 180 rounds | 0.68 | 0.20 | 0.12 | 0.39 |
| Covertype, 40 rounds | 3.71 | 0.92 | 0.85 | 1.74 |
| Covertype, 400 rounds | 39.2 | 8.0 | 6.3 | 12.2 |
| Covertype's test accuracy after 400 rounds | 0.8995 | 0.8985 | 0.8903 | 0.8546 |

LightGBM stays 1.5 to 1.8 times as fast on the two smallest problems. All of Tabsmith's code
here is safe Rust and its model is byte-identical at every thread count, which neither library
promises: LightGBM gave two different models in two runs at the same thread count on Covertype's
400 rounds, and its model with quantized gradients changes with the thread count.

### What you would otherwise write yourself

| | Tabsmith | Typical Python project |
|---|---|---|
| Preprocessing fitted on training rows only, applied identically at inference | built in, one implementation | your code (a frequent source of leakage and train/serve skew) |
| Entity-aware split (no customer in both train and test) | `--group` | your code |
| Test set used once per data version, recorded | enforced | discipline |
| Old vs new model on the same unseen rows after a data update | automatic in `tabsmith train` | your code |
| Model + preprocessing + schema + label mapping + evidence in one verified artifact | the bundle | pickle/joblib + conventions |
| Exact, bit-identical resume after a crash | `tabsmith resume` | rarely available |
| Actionable errors with a stable code and the next command | every error | stack traces |

### How it relates to other tools

| | What it is | Where Tabsmith differs |
|---|---|---|
| **scikit-learn, LightGBM, XGBoost** | the reference training libraries, in Python and C++ | Tabsmith is one tool for the whole job, from the CSV to a verified bundle, and ships the model without Python; it also imports LightGBM's and XGBoost's trees ([above](#bring-a-model-from-xgboost-or-lightgbm)). Its trees are a plain histogram GBDT (no sampling, no native categorical splits); against LightGBM and XGBoost they are on par in quality and between the two in speed ([above](#tabsmith-vs-python)), and LightGBM has the larger feature set |
| **[linfa](https://github.com/rust-ml/linfa), [smartcore](https://github.com/smartcorelib/smartcore)** | machine-learning algorithm collections in Rust, in the spirit of scikit-learn | They give you algorithms; Tabsmith gives you the workflow around them: splits with leakage checks, one preprocessing implementation, the test-set ledger, bundles, exact resume, conformal intervals, and a model compiled into `no_std` code with proofs. Tabsmith does not aim to offer every algorithm |
| **[Burn](https://burn.dev), [candle](https://github.com/huggingface/candle)** | deep-learning frameworks in Rust | Tabsmith trains its networks with Burn and would be a user of either. Its runtime depends on neither: inference is a few hundred lines of its own kernels (tabsmith-embedded), shared with the compiled models |
| **[PyO3](https://pyo3.rs), ONNX runtimes** | call Python from Rust, or run exported models | Both keep the model outside Rust's type system. Tabsmith's `model!` makes the model's contract types and its weights constants, so a misspelled field or category does not compile, and the compiler can bound the outputs and generate the proofs |
| **`xgb`, `lightgbm3`, `gbdt`, `ort`; m2cgen, TL2cgen; emlearn** | run gradient-boosted trees trained in Python: from Rust, as generated Rust source (m2cgen), or on microcontrollers through generated C (TL2cgen, m2cgen). emlearn generates C for scikit-learn's own decision trees and forests, not for XGBoost or LightGBM models | Tabsmith is one more way to do this, not the only one. What it brings together: XGBoost's margins bit for bit, `no_std` Rust that allocates nothing, output bounds the compiler computes, and Kani proofs. No measured comparison with these tools exists yet |

## How it works

```
tabsmith             model! and the kernels, and with the feature `runtime` the runtime      ← your app depends on this
tabsmith-contracts   config layering, errors, schemas, run/bundle/evaluation records
tabsmith-embedded    the numeric kernels (no_std), shared by the runtime and by compiled models
tabsmith-runtime     bundle verification, the shared transform, model execution, Predictor   ← …or on this alone
tabsmith-macros      model!: a bundle compiled into Rust code at build time
tabsmith-workflow    snapshots, splits, fitting, training (Burn: CPU, Vulkan, CUDA; own GBDT), evaluation, bundles, imports from XGBoost and LightGBM, reports
tabsmith-cli         the `tabsmith` binary (train, run, compare, evaluate, bundle, predict, serve, audit, import, report, …)
```

The candidates are a linear model and a small MLP (trained with
[Burn](https://burn.dev)) and gradient-boosted trees (Tabsmith's own deterministic
histogram GBDT). GPU training is an opt-in build (`cargo install tabsmith-cli --features gpu`);
a GPU is chosen automatically only when it is
[certified](docs/design-decisions.md#d11-gpu-training-is-opt-in-planned-and-certified)
on that machine and expected to be faster.

Every step has a step-by-step command too (`tabsmith plan`, `run`, `compare`,
`evaluate`, `bundle build`, `resume`, `audit`, `import`, …) — see `tabsmith --help`, the
[command reference](crates/tabsmith-cli/README.md#commands) and [the docs](#documentation).

## Status

Tabsmith 0.5 is young. What is solid and tested (322 automated tests and 17 doctests,
including process-level ones that drive the real binary, and property tests): the
workflow above for all three tasks, exact resume, bundles and the runtime, models
compiled into code (with [Kani proofs](reports/kani/) that their prediction never panics, and
that each compiled tree is the runtime's tree and stays within its part of the bounds), rules over regions of
inputs ([proved or refuted](reports/rules/2026-11-06-windows-x86_64/) on three public datasets),
models imported from XGBoost and LightGBM ([checked](reports/import/2026-11-06-windows-x86_64/)
against the libraries' own outputs), and reference checks against scikit-learn. The measured evidence: the
[acceptance report](reports/implementation-acceptance.md), made on version 0.4, for the
binary workflow, exact resume, bundles and the reference checks;
[three public datasets](reports/datasets/2026-10-31-windows-x86_64/) for all three tasks; the
[inference report](reports/inference/2026-10-31-windows-x86_64/) for compiled models.
Three GPU paths are [certified](reports/gpu/), and the bundle loader was
[fuzzed](reports/fuzz/) for 5.3 million inputs without a crash. The trees train
[1,000,000 rows](reports/training/2026-11-01-wsl-linux-x86_64/#a-million-rows) end to end in 15 s, 1.2 s of it the boosting rounds, and give
[the same model on Windows and Linux](reports/training/2026-11-01-wsl-linux-x86_64/#windows).

Not done yet, by design or for lack of hardware:

- **GPU**: an opt-in build. GPU paths are certified only where they were run (an RTX 5090 and an AMD integrated GPU on Windows, [reports/gpu](reports/gpu/)); CUDA trains in TF32, which must be requested explicitly (`execution.precision = "tf32"`), because the matmul library has no fp32 switch. Asking for a GPU that is not there is an error, never a silent fallback.
- **Platforms**: certified on Linux x86_64, where the acceptance run above was made. The full test suite also passes on Windows x86_64 and, in CI, on macOS (Apple Silicon); both are reported as "not certified" by design in 0.5. The Linux arm64 and macOS Intel binaries are built but not tested.
- **Tasks**: binary, multiclass and regression on one table, with stratified, grouped (`--group`) or chronological (`--time`) splits. Ranking, survival and multi-table data are not supported.
- **Imports**: gradient-boosted trees over numeric features from XGBoost (bit for bit) and LightGBM (within a reported bound). A field whose splits send a missing value both ways refuses missing values, because the format has no per-split direction yet; categorical splits are refused.
- **macOS**: checked only by CI's Apple Silicon runners; nobody has run Tabsmith on a Mac by hand. The Linux results in the reports come from WSL on the development machine.
- **Users**: no formal user study yet — feedback and issues are very welcome.

The [implementation backlog](docs/implementation-backlog.md) lists the status of
every planned item.

## Contributing

Bug reports with a reproduction, tests and careful fixes are the most valuable
contributions. [CONTRIBUTING.md](CONTRIBUTING.md) has the ground rules and the commands
that run every check CI runs. Questions and ideas are welcome as
[issues](https://github.com/NatMartini/Tabsmith/issues).

## Documentation

[Technical report](docs/technical-report.md) · [Design decisions](docs/design-decisions.md) ·
[Architecture](docs/architecture.md) · [Configuration](docs/configuration.md) ·
[Bundle format](docs/bundle-format.md) · [Importing models](docs/import.md) · [Errors](docs/errors.md) ·
[Command reference](crates/tabsmith-cli/README.md#commands) · [Security](SECURITY.md) ·
[Extension walkthrough (LLM task)](docs/extension-walkthrough-llm.md) ·
[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Reports](reports/)

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT)
at your option. The bundled sample dataset generator produces synthetic data (CC0).
