//! Compile a gradient-boosted model into your Rust code: one trained with XGBoost or LightGBM
//! and brought in with `tabsmith import`, or one that Tabsmith trained from a CSV file.
//!
//! ```
//! tabsmith::model!(defects, "../../fixtures/bundles/imported-xgboost-binary");
//!
//! let reading = defects::Input { vibration_rms: Some(2.4), ..defects::EXAMPLES[0] };
//! let p = defects::predict(&reading)?;
//! let margin = defects::outputs(&defects::features(&reading)?)[0]; // XGBoost's margin, bit for bit
//! println!("{} (p = {:.3}, margin {margin})", p.label, p.probability);
//! # Ok::<(), tabsmith::embedded::InputError>(())
//! ```
//!
//! [`model!`] reads a Tabsmith bundle while your crate compiles, verifies it as the runtime
//! does, and generates a module: the model's inputs as types, `predict`, and what the compiler
//! knows about the model, such as the bounds of its outputs over every possible input. The
//! generated code is `no_std` and allocates nothing, and the `kani` option adds proofs for the
//! Kani model checker.
//!
//! - [`embedded`] is tabsmith-embedded: the `no_std` arithmetic that the generated code calls,
//!   and the types it shares, such as [`embedded::InputError`].
//! - The `runtime` feature adds `tabsmith::runtime`, which is tabsmith-runtime: it loads and
//!   verifies a bundle while the program runs, with the standard library, and predicts the
//!   same bits as the compiled module.
#![no_std]
#![warn(missing_docs)]

/// tabsmith-embedded: the kernels that the code [`model!`] generates calls, and the types
/// it shares with the runtime.
pub use tabsmith_embedded as embedded;

/// tabsmith-runtime, with the `runtime` feature: bundles loaded and verified while the
/// program runs.
#[cfg(feature = "runtime")]
pub use tabsmith_runtime as runtime;

/// What [`model!`] expands to. Not part of the public interface.
#[doc(hidden)]
pub mod __private {
    pub use tabsmith_macros::model;
}

/// Compiles a Tabsmith bundle into a module of Rust code while your crate builds.
///
/// `tabsmith::model!(name, "path/to/bundle")` reads the bundle at the path, relative to your
/// crate's `Cargo.toml`, and generates the module `name`. After the path come the options
/// `kani`, `tree_code` or `tree_arrays`, and `rule(…)`. This is [`tabsmith_macros::model!`],
/// with the same syntax, options, errors and generated module, which its documentation
/// describes in full. Called through this crate, the generated code reaches tabsmith-embedded
/// as [`tabsmith::embedded`](crate::embedded), so your crate needs no other dependency.
///
/// ```
/// tabsmith::model!(defects, "../../fixtures/bundles/imported-xgboost-binary");
///
/// // The margin is XGBoost's, and the probability is its logistic function, in f64.
/// let reading = defects::Input { vibration_rms: Some(2.4), ..defects::EXAMPLES[0] };
/// let margin = defects::outputs(&defects::features(&reading)?);
/// let p = defects::decode(&margin);
/// assert_eq!(p, defects::predict(&reading)?);
///
/// // Computed by the compiler: no input gets a probability outside these bounds.
/// let [lo, hi] = defects::PROBABILITY_BOUNDS;
/// assert!(lo <= p.probability && p.probability <= hi);
///
/// // A field whose trees send a missing value different ways refuses one, rather than
/// // predicting what XGBoost would not.
/// let without = defects::Input { humidity: None, ..reading };
/// assert_eq!(defects::predict(&without), Err(tabsmith::embedded::InputError::Missing { field: "humidity" }));
/// # Ok::<(), tabsmith::embedded::InputError>(())
/// ```
#[macro_export]
macro_rules! model {
    ($($args:tt)*) => {
        $crate::__private::model! { @crate $crate::embedded; $($args)* }
    };
}
