# Bundle format (version 1)

[中文](#中文)

A bundle is an immutable directory created by `tabsmith bundle build` (or by `tabsmith import`
from an XGBoost or LightGBM model, [docs/import.md](import.md)). It contains
everything needed to predict and nothing else: no training data, no optimizer
state, no credentials, no code.

```text
bundles/run-002/
  manifest.json          format/recipe/runtime versions, provenance, sha256 of every file
  input.schema.json      named, typed input fields; missing/extra/unknown/NaN policies
  output.schema.json     task and target; binary: labels, probability meaning, threshold;
                         multiclass: classes; regression: target scale
  transform.json         frozen standard transform (tabsmith.std-tabular.v2)
  model.config.json      engine-neutral model: dense layers (tabsmith.dense.v1)
                         or a tree ensemble (tabsmith.trees.v1)
  model.safetensors      the model's tensors (below)
  evaluation.json        held-out test evaluation of the source run + validation metrics
                         (an imported model: status `imported`, no metrics)
  examples/input.json    synthetic records built from transform statistics (no training rows)
  examples/expected.json outputs produced at build time, tolerance 1e-6
  conformal.json         optional: split conformal calibration (alpha, quantile, method)
  importance.json        optional: permutation importance of the input fields
```

The two optional files are written when the project's data is still available at
build time (they are computed on the validation split) and listed in the manifest like
every other file. With `conformal.json`, every prediction carries an `interval`
(regression: `value ± quantile`, in the target's units) or a `prediction_set`
(classification: the labels whose score, `1 − probability`, is at most `quantile`, computed
as the calibration computed it); on rows
distributed like the calibration rows the truth lies inside with probability about
`1 − alpha` (0.1 by default). The calibration rows also selected the model, so the
guarantee is approximate; the test split is not touched. `importance.json` lists every
input field with the drop of the selection metric when its values are shuffled across
the validation rows (three shuffles, mean and spread), largest first.

## Models and outputs

| `model.config.json` `format` | `model.safetensors` |
|---|---|
| `tabsmith.dense.v1` (`linear`, `small-mlp`) | F32 `layers.{i}.weight` `[out, in]` and `layers.{i}.bias` `[out]`; ReLU between layers |
| `tabsmith.trees.v1` (`gbdt`, and imported models) | All trees' nodes concatenated: `trees.roots` (I32, one root per tree), `trees.feature` (I32, −1 marks a leaf), `trees.threshold` (F32; `x[feature] <= threshold` goes left), `trees.left` / `trees.right` (I32 child indices, always greater than the parent's and inside the same tree), `trees.value` (F32 leaf values, already scaled by the learning rate) |

A tree model's config may carry `monotone`, one sign per feature (`1` increasing, `-1`
decreasing, `0` none; absent when there are none): the constraints the trees were
trained under. A loader checks that every tree keeps them (at each split on a
constrained feature, every leaf on the lesser side is at most every leaf on the greater
side) and refuses the bundle otherwise, so the claim cannot be edited in. Such a bundle
records `min_runtime_version` 0.2.0, because the 0.1.0 runtime rejects the unknown
field; every other bundle Tabsmith trains keeps 0.1.0.

Two fields describe models imported from other libraries, and are left out otherwise, so
every other bundle keeps its bytes and its id. A tree model's `sum` is `f32` when its
leaves are added as XGBoost adds them: each output starts from its base score rounded to f32
and adds one leaf per tree in f32, in tree order (Tabsmith's own trees add in f64 and round
once, `f64`, the default). A numeric feature's `missing` in `transform.json` is `refuse` when
no single value takes the way the model's splits send a missing value: a record without the
field is refused (`E_INVALID_VALUE`) instead of imputed, and the field is not `nullable`. A
runtime that does not know these fields refuses the bundle (unknown field) rather than add or
impute differently, and an imported bundle records `min_runtime_version` 0.5.0, the first
runtime that knows these fields, whichever version imported it.

A tree model's output starts from `base_score` (or `base_scores[k]`) and adds one leaf
per tree; with K outputs, tree `t` adds to output `t % K`. The model config's `output`
field states what the outputs mean, and the output schema how they become a prediction:

| Task | Model outputs | Prediction (JSON, flat) |
|---|---|---|
| binary | one logit → sigmoid | `label`, `probability` (of the positive label), `is_positive` (`probability >= threshold`) |
| multiclass | K logits → softmax | `label` (most probable class), `probability` (its probability), `probabilities` (all K, in `classes` order) |
| regression | one standardised value | `label` (the value as text), `value` = output × `target_scale.std` + `target_scale.mean` |

Every prediction also lists `unseen_categories` when a field held a category not seen in
training (encoded as no known category under `unknown_category = "ignore"`).

## Identity and loading

Identity: `bundle_id = "b-" + sha256(lines + claims)[..16]`, where `lines` is
`"path\0sha256\n"` for every listed file sorted by path, and `claims` is the
canonical-JSON hash of every manifest field except `bundle_id`, `created_at` and
`files` (versions, provenance, evaluation status and metrics, threshold, device
list, ...). Changing a file, or editing a claim in `manifest.json` to hide a
change, makes the recorded id stop matching and the bundle is refused. The id leaves
out `created_at`, the time of the build, so nothing checks that field: a bundle whose
time was changed still loads.

Loading (`Predictor::load`) is all-or-nothing:

1. `manifest.json` parses; `bundle_format == 1`; `min_runtime_version` ≤ runtime;
   transform and model formats are implemented; precision is FP32; the requested
   device is listed (only `cpu` in this release).
2. Every required file is declared, every declared path is a safe relative path,
   exists, and matches its SHA-256 and size. Files that are not listed, and
   symbolic links, are refused. Each file is read once, so what was hashed is
   what gets parsed. The recorded `bundle_id` must equal the recomputed one, and
   the manifest's evaluation claims must agree with `evaluation.json`.
3. Schemas, transform and model are mutually consistent (dimensions, field names,
   distinct labels or classes, the task's number of outputs); weights are finite and
   have the declared shapes; tree indices stay inside their tree and point forward.

`tabsmith bundle check` / `Predictor::self_check` additionally run
`examples/input.json` and compare with `examples/expected.json`.

Status in `evaluation.json` / manifest `evaluation_status`:
`evaluated` (built after `tabsmith evaluate --run <id> --split test`, or from a
run whose weights are identical to an evaluated run's on the same data version)
or `unevaluated-candidate` (built with `--allow-unevaluated`) or `imported` (made by
`tabsmith import`; `evaluation.json` then has no `valid` metrics). `tabsmith predict`
and `tabsmith serve` without `--bundle` use the newest `evaluated` bundle of the
project, and a candidate only when no bundle was evaluated.

Updates: `PredictorHandle::try_update(dir, opts)` loads and self-checks the new
bundle in a separate instance; only then is it swapped in. Updates are
serialized, so each one is compared with the predictor it replaces. A breaking
contract change is refused unless `LoadOptions::allow_contract_change(true)`:
new required input fields, changed field kinds or types, stricter missing /
unknown-category policies, or a different target, label mapping or threshold.
On any failure the old predictor stays active and the error says so. The
returned `UpdateReport` lists `schema_changes` and `output_changes`, so even
allowed changes are visible. Rollback is `rollback_to(old_dir, opts)` — the old
bundle is unchanged on disk.

Version rules: `bundle_format` must equal 1; versions are strict
`major.minor.patch`; a bundle whose `min_runtime_version` is newer than the
runtime is refused with `E_BUNDLE_INCOMPATIBLE`. Unknown JSON fields in
any bundle file are refused (`deny_unknown_fields`) instead of being silently
ignored.

---

## 中文

模型包是 `tabsmith bundle build`（或从 XGBoost、LightGBM 模型用 `tabsmith import` 导入，见 [docs/import.md](import.md)）生成的不可变目录。它包含预测所需的一切，且仅此而已：不含训练数据、优化器状态、凭据或代码。各文件含义见上方目录树。

模型有两种格式：全连接网络 `tabsmith.dense.v1`（`linear`、`small-mlp`）和树集成 `tabsmith.trees.v1`（`gbdt`，所有树的节点拼接为扁平数组，子节点下标总大于父节点）。输出按任务解释：二分类为一个 logit（sigmoid 后得到正类概率与 `is_positive`）；多分类为 K 个 logit（softmax 后得到 `probabilities`，`label` 为最可能的类别）；回归为一个标准化值（乘以 `target_scale.std` 再加 `target_scale.mean` 得到 `value`）。

身份：`bundle_id = "b-" + sha256(lines + claims)[..16]`。其中 `lines` 是所有已列出文件按路径排序后的 `"path\0sha256\n"`；`claims` 是 manifest 中除 `bundle_id`、`created_at`、`files` 之外所有字段（版本、来源、评估状态与指标、阈值、设备列表等）的规范 JSON 哈希。修改任何文件，或改动 `manifest.json` 中的声明来掩盖修改，都会导致记录的 id 与重新计算的 id 不一致，模型包会被拒绝加载。id 不包含构建时间 `created_at`，所以没有任何检查覆盖这个字段：改过时间的模型包照样能加载。

加载（`Predictor::load`）要么完全成功，要么什么都不加载：

1. `manifest.json` 可解析；`bundle_format == 1`；`min_runtime_version` 不高于当前运行时；变换和模型格式已实现；精度为 FP32；请求的设备在列表中（本版本只有 `cpu`）。
2. 每个必需文件都已声明；每个声明的路径都是安全的相对路径、存在，且 SHA-256 与大小一致。未列出的文件和符号链接会被拒绝。每个文件只读取一次，因此校验哈希的内容就是被解析的内容。记录的 `bundle_id` 必须等于重新计算的值，manifest 中的评估声明必须与 `evaluation.json` 一致。
3. schema、变换和模型彼此一致（维度、字段名、标签不同）；权重为有限值且形状符合声明。

`tabsmith bundle check` / `Predictor::self_check` 还会运行 `examples/input.json`，并与 `examples/expected.json` 比对。

两个可选文件在构建模型包时项目数据仍在的情况下写入，并像其他文件一样列入 manifest：`conformal.json`（在验证集上做的 split conformal 校准：alpha、分位数、方法）
和 `importance.json`（各输入字段的置换重要性）。有 `conformal.json` 时，每条预测都带 `interval`（回归：`value ± quantile`，目标单位）或 `prediction_set`
（分类：得分 `1 − 概率` 不超过 `quantile` 的标签，得分按校准时的算法计算）；在与校准行同分布的行上，真值落在其中的概率约为 `1 − alpha`（默认 0.1）。校准行同时也选择了模型，所以这个保证是近似的；
测试集不会被动用。树模型的 `model.config.json` 可以带 `monotone`（每个特征一个符号）：训练时遵守的单调约束，加载器会检查每棵树是否真的遵守，否则拒绝加载。

两个字段只出现在从其他库导入的模型中，其他模型包都不写，所以字节和 id 都不变。树模型的 `sum` 为 `f32` 时，叶子按 XGBoost 的方式相加：每个输出从舍入到 f32 的起始值开始，按树的顺序在 f32 中逐棵相加（Tabsmith 自己的树在 f64 中相加、最后舍入一次，即默认的 `f64`）。`transform.json` 中数值特征的 `missing` 为 `refuse` 时，表示没有单个值能沿模型切分送缺失值的方向走：缺这个字段的记录被拒绝（`E_INVALID_VALUE`），而不是被填补，该字段也不是 `nullable`。不认识这两个字段的运行时会拒绝加载（未知字段），而不是用不同的方式相加或填补；导入的模型包把 `min_runtime_version` 记为 0.5.0，即第一个认识这两个字段的运行时，不随导入它的命令的版本变化。

`evaluation.json` 和 manifest 中的 `evaluation_status`：`evaluated`（在 `tabsmith evaluate --run <id> --split test` 之后构建，或者来自一个与同一数据版本上已评估 Run 权重完全相同的 Run）或 `unevaluated-candidate`（使用 `--allow-unevaluated` 构建），或 `imported`（由 `tabsmith import` 生成，此时 `evaluation.json` 没有 `valid` 指标）。不带 `--bundle` 时，`tabsmith predict` 和 `tabsmith serve` 使用项目中最新的 `evaluated` 模型包；只有在没有任何已评估模型包时才使用候选包。

更新：`PredictorHandle::try_update(dir, opts)` 先在独立实例中加载并自检新包，通过后才切换。更新是串行的，因此每次都与它要替换的预测器比较。破坏性的契约变化默认被拒绝，除非设置 `LoadOptions::allow_contract_change(true)`：新增必需输入字段、字段种类或类型改变、更严格的缺失值/未知类别策略，或目标列、标签映射、阈值改变。任何失败都会让旧预测器继续生效，错误信息会说明这一点。返回的 `UpdateReport` 列出 `schema_changes` 和 `output_changes`，即使被允许的变化也清晰可见。回退使用 `rollback_to(old_dir, opts)`——旧包在磁盘上保持不变。

版本规则：`bundle_format` 必须等于 1；版本号必须是严格的 `major.minor.patch`；如果模型包的 `min_runtime_version` 高于当前运行时，会以 `E_BUNDLE_INCOMPATIBLE` 拒绝。所有模型包文件中的未知 JSON 字段都会被拒绝（`deny_unknown_fields`），而不是被静默忽略。
