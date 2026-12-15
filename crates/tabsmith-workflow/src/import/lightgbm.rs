//! LightGBM's text model (`booster.save_model("model.txt")`).
//!
//! LightGBM compares f64 inputs with f64 thresholds and adds f64 leaves in f64; the reader
//! of dense input (a NumPy array or a DataFrame, also CSC matrices and text files) first reads
//! an input with |x| <= `kZeroThreshold` (1e-35) as 0. The bundle holds f32 values: each
//! threshold, moved past that zero band where it lies inside it, then rounded down, which
//! splits every f32 input as LightGBM's dense prediction does; and each leaf rounded to the
//! nearest f32, which moves the outputs by a bound the import computes. LightGBM's CSR and
//! Arrow readers compare raw values instead, so there an input with 0 < |x| <= 1e-35 at a
//! threshold inside the band can take the other branch.

use std::collections::HashMap;

use tabsmith_contracts::Result;
use tabsmith_contracts::config::Task;

use super::{Forest, Library, MAX_FEATURES, Node, invalid, unsupported};

/// LightGBM's `kZeroThreshold` (`1e-35f`): inputs this close to 0 count as zero.
const ZERO: f64 = 1e-35f32 as f64;

/// The largest f32 at most `t`: `x <= t` and `x <= round_down(t)` agree for every finite f32
/// `x` (above the f32 range, `f32::MAX` lets every one through, like `t`).
fn round_down(t: f64) -> f32 {
    let f = t as f32;
    let f = if f64::from(f) > t { f.next_down() } else { f };
    f.min(f32::MAX)
}

/// The threshold that splits LightGBM's inputs as its dense reader does. That reader reads
/// an input with |x| <= `ZERO` as 0 before it compares (`RowPairFunctionFromDenseMatrix` in
/// `c_api.cpp` keeps only values with |x| > `kZeroThreshold`, and NaN; the CSC and file
/// readers do the same, the CSR and Arrow readers do not), so a threshold inside the band
/// splits the whole band as it splits 0: one in [-ZERO, 0) sends the band right, which
/// `x <=` the f32 just under -1e-35 reproduces, and one in [0, ZERO) sends it left, which
/// `x <= ZERO` reproduces. Elsewhere the band is on the side 0 is on anyway, and the
/// threshold stays. Rounded down, it splits every f32 input as LightGBM's dense prediction
/// does.
fn effective(t: f64) -> f64 {
    if (-ZERO..0.0).contains(&t) {
        f64::from((-(ZERO as f32)).next_down())
    } else if (0.0..ZERO).contains(&t) {
        ZERO
    } else {
        t
    }
}

fn list<T: std::str::FromStr>(kv: &HashMap<&str, &str>, key: &str, len: usize, t: usize) -> Result<Vec<T>> {
    let text = kv.get(key).ok_or_else(|| invalid(format!("tree {t} has no {key}")))?;
    let v = text
        .split_whitespace()
        .map(|s| s.parse::<T>().map_err(|_| invalid(format!("tree {t}'s {key} holds `{s}`"))))
        .collect::<Result<Vec<T>>>()?;
    if v.len() != len {
        return Err(invalid(format!("tree {t}'s {key} has {} values, {len} expected", v.len())));
    }
    Ok(v)
}

pub(super) fn parse(text: &str) -> Result<Forest> {
    // A header of key=value lines and flags, then one block per tree, then "end of trees".
    let mut header: HashMap<&str, &str> = HashMap::new();
    let mut flags: Vec<&str> = Vec::new();
    let mut trees: Vec<HashMap<&str, &str>> = Vec::new();
    let mut ended = false;
    for line in text.lines().skip(1) {
        let line = line.trim();
        if line == "end of trees" {
            ended = true;
            break;
        }
        if line.is_empty() {
            continue;
        }
        if line.starts_with("Tree=") {
            trees.push(HashMap::new());
            continue;
        }
        match line.split_once('=') {
            Some((k, v)) => {
                trees.last_mut().unwrap_or(&mut header).insert(k, v);
            }
            None if trees.is_empty() => flags.push(line),
            None => {}
        }
    }
    if !ended {
        return Err(invalid("the model ends before `end of trees`"));
    }
    let version = header.get("version").copied().unwrap_or("unknown").to_string();
    let objective = header.get("objective").copied().unwrap_or("").to_string();
    if flags.contains(&"average_output") {
        return Err(unsupported("a random forest (boosting=rf averages its trees)"));
    }
    let num = |key: &str| -> Result<usize> {
        header
            .get(key)
            .ok_or_else(|| invalid(format!("the header has no {key}")))?
            .trim()
            .parse()
            .map_err(|_| invalid(format!("the header's {key} is not a count")))
    };
    let n_features = num("max_feature_idx")?
        .checked_add(1)
        .filter(|&n| n <= MAX_FEATURES)
        .ok_or_else(|| unsupported(format!("more than {MAX_FEATURES} features")))?;
    let n_class = num("num_class")?;
    let per_round = num("num_tree_per_iteration")?;
    let mut words = objective.split_whitespace();
    let name = words.next().unwrap_or("");
    let params: HashMap<&str, &str> = words.filter_map(|w| w.split_once(':')).collect();
    let plain = objective
        .split_whitespace()
        .skip(1)
        .filter(|w| !w.contains(':'))
        .collect::<Vec<_>>();
    let task = match name {
        "binary" => {
            let sigmoid = params.get("sigmoid").map_or(Ok(1.0), |s| s.parse::<f64>()).unwrap_or(f64::NAN);
            if sigmoid != 1.0 {
                return Err(unsupported(format!(
                    "a binary model with sigmoid {sigmoid} (Tabsmith's probability is sigmoid(output))"
                )));
            }
            Task::Binary
        }
        "multiclass" => Task::Multiclass,
        "regression" | "regression_l1" | "huber" | "fair" | "quantile" | "mape" if plain.is_empty() => Task::Regression,
        "regression" if plain.contains(&"sqrt") => {
            return Err(unsupported(
                "a regression trained on the square root of its target (reg_sqrt): its outputs are squared",
            ));
        }
        o => {
            let why = match o {
                "poisson" | "gamma" | "tweedie" => {
                    "its outputs are the exponential of the raw score, and a Tabsmith regression output is linear"
                }
                "multiclassova" => "one sigmoid per class rather than a softmax",
                "cross_entropy" | "cross_entropy_lambda" => "a probability target rather than labels",
                "lambdarank" | "rank_xendcg" => "it ranks rather than predicts a label or a value",
                _ => "Tabsmith does not know how it turns a raw score into a prediction",
            };
            return Err(unsupported(format!("objective `{objective}`: {why}")).next(
                "train with binary, multiclass or a regression with an identity link (regression, regression_l1, huber, fair, quantile, mape)",
            ));
        }
    };
    let n_outputs = if task == Task::Multiclass { n_class } else { 1 };
    if task == Task::Multiclass && n_outputs < 3 {
        return Err(unsupported(format!("a multiclass model of {n_outputs} classes")).next("train two classes with objective=binary"));
    }
    if per_round != n_outputs {
        return Err(invalid(format!("{per_round} trees per round for {n_outputs} outputs")));
    }
    let names: Vec<String> = match header.get("feature_names") {
        Some(s) => s.split_whitespace().map(str::to_string).collect(),
        None => (0..n_features).map(|i| format!("Column_{i}")).collect(),
    };
    if names.len() != n_features {
        return Err(invalid(format!("the model names {} features but has {n_features}", names.len())));
    }
    if trees.is_empty() {
        return Err(invalid("the model has no trees"));
    }
    if n_outputs > trees.len() {
        return Err(unsupported(format!(
            "{n_outputs} classes for {} trees: each class needs at least one tree",
            trees.len()
        )));
    }

    let mut forest = Forest::new(Library::LightGBM, version, objective.clone(), task, names, n_outputs);
    // Per output: the leaves' rounding, and the largest leaf, summed over its trees.
    let (mut rounding, mut largest) = (vec![0f64; n_outputs], vec![0f64; n_outputs]);
    let mut listed = Vec::with_capacity(trees.len());
    for (t, kv) in trees.iter().enumerate() {
        let (nodes, round, big) = tree(kv, t, n_features)?;
        rounding[t % n_outputs] += round;
        largest[t % n_outputs] += big;
        listed.push((t % n_outputs, (t, nodes)));
    }
    for (t, nodes) in Forest::interleave(listed, n_outputs)? {
        forest.push_tree(&nodes, 0, t)?;
    }
    // |Σ f32 leaves − Σ f64 leaves| plus both sums' roundings (n additions each, every partial
    // sum at most Σ |leaf|) plus rounding the output to f32.
    let n_trees = trees.len() as f64;
    forest.max_output_difference = rounding
        .iter()
        .zip(&largest)
        .map(|(r, l)| r + l * (n_trees * f64::EPSILON + f64::from(f32::EPSILON) / 2.0))
        .fold(0.0, f64::max);
    forest.notes = vec![
        format!(
            "LightGBM's leaves are f64; the bundle holds the nearest f32, so its outputs differ from LightGBM's raw scores by at most {:.2e} for inputs that are f32 values",
            forest.max_output_difference
        ),
        "thresholds are rounded down to f32 after LightGBM's zero band (its dense reader, for a NumPy array or a DataFrame, reads |x| <= 1e-35 as 0): every input that is an f32 value takes the branch LightGBM's dense prediction takes; its CSR and Arrow readers compare raw values, so an input with 0 < |x| <= 1e-35 can differ there".into(),
    ];
    Ok(forest)
}

/// One tree's nodes (internal nodes first, then leaves), the largest rounding of a leaf to
/// f32 and the largest |leaf|.
fn tree(kv: &HashMap<&str, &str>, t: usize, n_features: usize) -> Result<(Vec<Node>, f64, f64)> {
    let leaves: usize = kv
        .get("num_leaves")
        .and_then(|s| s.trim().parse().ok())
        .filter(|&n| n >= 1)
        .ok_or_else(|| invalid(format!("tree {t} has no num_leaves")))?;
    if kv.get("num_cat").is_some_and(|s| s.trim() != "0") {
        return Err(unsupported(format!("tree {t} has categorical splits")).next("one-hot encode categorical features before training"));
    }
    if kv.get("is_linear").is_some_and(|s| s.trim() != "0") {
        return Err(unsupported(format!("tree {t} is a linear tree (linear_tree=true)")));
    }
    let values: Vec<f64> = list(kv, "leaf_value", leaves, t)?;
    let mut nodes = Vec::with_capacity(2 * leaves - 1);
    let (mut round, mut big) = (0f64, 0f64);
    let mut leaf_nodes = Vec::with_capacity(leaves);
    for &v in &values {
        let v32 = v as f32;
        if !v.is_finite() || !v32.is_finite() {
            return Err(invalid(format!("tree {t} has leaf value {v}")));
        }
        round = round.max((f64::from(v32) - v).abs());
        big = big.max(v.abs());
        leaf_nodes.push(Node::Leaf(v32));
    }
    if leaves == 1 {
        return Ok((leaf_nodes, round, big));
    }
    let inner = leaves - 1;
    let feature: Vec<usize> = list(kv, "split_feature", inner, t)?;
    let threshold: Vec<f64> = list(kv, "threshold", inner, t)?;
    let decision: Vec<u32> = list(kv, "decision_type", inner, t)?;
    let left: Vec<i64> = list(kv, "left_child", inner, t)?;
    let right: Vec<i64> = list(kv, "right_child", inner, t)?;
    // Internal node i is node i; leaf j (written ~j) is node inner + j.
    let child = |c: i64| -> Result<usize> {
        let id = if c >= 0 { c as usize } else { inner + (!c) as usize };
        if (c >= 0 && id < inner) || (c < 0 && id < inner + leaves) {
            Ok(id)
        } else {
            Err(invalid(format!("tree {t} has a child {c}")))
        }
    };
    for i in 0..inner {
        let (f, th, d) = (feature[i], threshold[i], decision[i]);
        if f >= n_features {
            return Err(invalid(format!("tree {t} splits on feature {f}")));
        }
        if d & 1 != 0 {
            return Err(
                unsupported(format!("tree {t} has a categorical split")).next("one-hot encode categorical features before training")
            );
        }
        if th.is_nan() {
            return Err(invalid(format!("tree {t} has a split without a threshold")));
        }
        let default_left = d & 2 != 0;
        // A missing value: as 0 (missing type None), by the default (NaN), or as zero, which
        // goes by the default however it compares (Zero): kept only when the default is where
        // the threshold sends values near 0 anyway. The stored threshold (`effective`) sends
        // the whole zero band the way it sends 0: left when th >= 0 (-0.0 included), right
        // when th < 0, so those are the splits whose default it reproduces.
        let missing_left = match (d >> 2) & 3 {
            0 => 0.0 <= th,
            2 => default_left,
            1 if (default_left && th >= 0.0) || (!default_left && th < 0.0) => default_left,
            1 => {
                return Err(unsupported(format!(
                    "tree {t} sends zero against its threshold (zero_as_missing=true); Tabsmith compares every value with the threshold"
                )));
            }
            m => return Err(invalid(format!("tree {t} has missing type {m}"))),
        };
        nodes.push(Node::Split {
            feature: f,
            threshold: round_down(effective(th)),
            missing_left,
            left: child(left[i])?,
            right: child(right[i])?,
        });
    }
    nodes.extend(leaf_nodes);
    Ok((nodes, round, big))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thresholds_round_down() {
        for t in [0.1f64, -0.1, 73.94295000000001, 1e-40, -1e-40, 3.0, 1e300, f64::INFINITY] {
            let r = round_down(t);
            assert!(f64::from(r) <= t, "{t}");
            assert!(f64::from(r.next_up()) > t || r == f32::MAX, "{t}");
        }
        assert_eq!(round_down(-1e300), f32::NEG_INFINITY);
        assert_eq!(round_down(2.5), 2.5);
    }

    /// LightGBM's decision for a non-NaN input, as its C API reads it: |x| <= kZeroThreshold
    /// becomes 0 (`RowPairFunctionFromDenseMatrix`), then `x <= t` in f64 (`tree.h`).
    fn lightgbm_goes_left(x: f32, t: f64) -> bool {
        let v = f64::from(x);
        let v = if v.abs() <= ZERO { 0.0 } else { v };
        v <= t
    }

    /// Thresholds in and around the zero band, where rounding down alone goes wrong: the
    /// common split at -1.0000000180025095e-35 (-kZeroThreshold) used to send the f32 input
    /// -1e-35, which LightGBM reads as 0, to the left.
    const BAND: [f64; 13] = [
        -ZERO,
        ZERO,
        -2.0 * ZERO,
        2.0 * ZERO,
        -0.5 * ZERO,
        0.5 * ZERO,
        0.0,
        -0.0,
        -1e-36,
        1e-36,
        -1e-30,
        0.5,
        -73.94295000000001,
    ];

    #[test]
    fn the_zero_band_splits_like_lightgbm() {
        let inputs = [
            -1e-35f32,
            1e-35,
            -1e-36,
            1e-36,
            0.0,
            -0.0,
            -2e-35,
            2e-35,
            f32::from_bits(1),
            -f32::from_bits(1),
        ];
        for t in BAND {
            let stored = round_down(effective(t));
            for x in inputs {
                assert_eq!(
                    x <= stored,
                    lightgbm_goes_left(x, t),
                    "threshold {t:e}, input {x:e}, stored {stored:e}"
                );
            }
        }
        // The case that motivated it: -1e-35 reads as 0, which a split at -kZeroThreshold
        // sends right.
        assert!(-1e-35f32 > round_down(effective(-ZERO)));
        assert!(-1e-35f32 <= round_down(-ZERO), "rounding down alone sends it left");
    }

    /// Every non-NaN f32 input (all 2^32 bit patterns) at the thresholds of `BAND`: the stored
    /// threshold sends it the way the rule of LightGBM's reader does. Run with
    /// `cargo test --release -p tabsmith-workflow --lib -- --ignored every_f32_input`.
    #[test]
    #[ignore = "exhaustive over 2^32 inputs; seconds in release, far longer in debug"]
    fn every_f32_input_takes_lightgbms_branch_in_the_zero_band() {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(64) as u64;
        let chunk = (1u64 << 32).div_ceil(threads);
        let failures: u64 = std::thread::scope(|s| {
            let workers: Vec<_> = (0..threads)
                .map(|w| {
                    s.spawn(move || {
                        let stored: Vec<f32> = BAND.iter().map(|&t| round_down(effective(t))).collect();
                        let mut bad = 0u64;
                        let end = ((w + 1) * chunk).min(1 << 32);
                        for bits in w * chunk..end {
                            let x = f32::from_bits(bits as u32);
                            if x.is_nan() {
                                continue;
                            }
                            for (&t, &s) in BAND.iter().zip(&stored) {
                                if (x <= s) != lightgbm_goes_left(x, t) {
                                    bad += 1;
                                }
                            }
                        }
                        bad
                    })
                })
                .collect();
            workers.into_iter().map(|h| h.join().expect("worker")).sum()
        });
        assert_eq!(failures, 0);
    }

    #[test]
    fn a_tiny_model_reads_and_refuses_what_it_cannot_reproduce() {
        let model = |decision: &str, objective: &str| {
            format!(
                "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\nmax_feature_idx=1\nobjective={objective}\n\
                 feature_names=a b\n\nTree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature=1\nthreshold=0.5\ndecision_type={decision}\n\
                 left_child=-1\nright_child=-2\nleaf_value=0.10000000000000001 -0.20000000000000001\nis_linear=0\nshrinkage=1\n\n\nend of trees\n"
            )
        };
        let f = parse(&model("2", "binary sigmoid:1")).unwrap();
        assert_eq!(f.feature, vec![1, -1, -1]);
        assert_eq!(f.value, vec![0.0, 0.1f32, -0.2f32]);
        assert_eq!(f.threshold[0], round_down(0.5));
        // Missing type None: a missing value goes as 0 does (left of 0.5).
        assert_eq!(f.missing[1].value(), Some(0.0));
        // 0.2 rounds by 3e-9; the f32 output's rounding adds up to 0.2 * 2^-24.
        assert!(
            f.max_output_difference > 1.4e-8 && f.max_output_difference < 1.6e-8,
            "{}",
            f.max_output_difference
        );
        // Missing type NaN, default right: just above 0.5.
        assert_eq!(
            parse(&model("8", "binary sigmoid:1")).unwrap().missing[1].value(),
            Some(0.5f32.next_up())
        );
        // Zero as missing, default left with zero left of the threshold: kept.
        assert!(parse(&model("6", "regression")).is_ok());
        // Zero as missing, default right although zero is left of the threshold: refused.
        assert!(parse(&model("4", "regression")).is_err());
        // The split LightGBM writes for zero as missing at -kZeroThreshold, default right: the
        // stored threshold sends the whole zero band right, as the default does, so it is kept.
        let at_minus_zero = model("4", "regression").replace("threshold=0.5", "threshold=-1.0000000180025095e-35");
        let f = parse(&at_minus_zero).unwrap();
        assert!(-1e-35f32 > f.threshold[0] && -2e-35f32 <= f.threshold[0], "{:e}", f.threshold[0]);
        // The same split with default left would send the zero band against its default: refused.
        assert!(parse(&at_minus_zero.replace("decision_type=4", "decision_type=6")).is_err());
        assert!(parse(&model("2", "binary sigmoid:2")).is_err());
        assert!(parse(&model("2", "poisson")).is_err());
        assert!(parse(&model("3", "regression")).is_err());
        assert!(parse(&model("2", "regression sqrt")).is_err());
        // Counts the file declares but does not back are refused, and cannot overflow.
        let text = model("2", "regression");
        for (old, new) in [
            ("max_feature_idx=1", "max_feature_idx=18446744073709551615"),
            ("max_feature_idx=1", "max_feature_idx=1048576"),
            (
                "num_class=1\nnum_tree_per_iteration=1",
                "num_class=99999999\nnum_tree_per_iteration=99999999",
            ),
        ] {
            let e = parse(
                &text
                    .replace(old, new)
                    .replace("objective=regression", "objective=multiclass num_class:99999999"),
            )
            .unwrap_err();
            assert_eq!(e.code, tabsmith_contracts::ErrorCode::ImportUnsupported, "{new}: {e:?}");
        }
    }
}
