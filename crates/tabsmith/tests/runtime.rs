//! The `runtime` feature: `tabsmith::runtime` is tabsmith-runtime, which loads and verifies a
//! bundle while the program runs. It loads the bundles that `tabsmith::model!` compiles, and
//! the two predict the same bits. `cargo test` turns the feature on for these tests through
//! the crate's dev-dependency on itself, so `cargo test --workspace` runs them.

use tabsmith::embedded::{FieldValue, Model};
use tabsmith::runtime::{LoadOptions, Outcome, Prediction, Predictor, Record};

tabsmith::model!(xgboost, "../../fixtures/bundles/imported-xgboost-binary");
tabsmith::model!(gbdt, "../../fixtures/bundles/binary-gbdt");

fn load(bundle: &str) -> Predictor {
    let dir = format!("{}/../../fixtures/bundles/{bundle}", env!("CARGO_MANIFEST_DIR"));
    Predictor::load(dir, LoadOptions::cpu()).unwrap()
}

/// A compiled module and a loaded bundle alike: both implement `tabsmith::embedded::Model`.
fn predict<M: Model>(model: &M, input: &M::Input) -> Result<M::Prediction, M::Error> {
    model.predict(input)
}

fn probability(p: &Prediction) -> f64 {
    match p.outcome {
        Outcome::Binary { probability, .. } => probability,
        _ => panic!("not a binary prediction: {p:?}"),
    }
}

/// The loaded bundle is the compiled one, and its examples predict the same label and the
/// same bits through both.
macro_rules! loaded_equals_compiled {
    ($test:ident, $m:ident, $bundle:literal) => {
        #[test]
        fn $test() {
            let loaded = load($bundle);
            assert_eq!(loaded.bundle_id(), $m::BUNDLE_ID);
            let records = &loaded.bundle().examples.records;
            assert_eq!(records.len(), $m::EXAMPLES.len());
            for (record, input) in records.iter().zip(&$m::EXAMPLES) {
                let at_run_time = predict(&loaded, &Record::from_json(record).unwrap()).unwrap();
                let compiled = predict(&$m::Model, input).unwrap();
                assert_eq!(at_run_time.label, compiled.label.as_str());
                assert_eq!(probability(&at_run_time).to_bits(), compiled.probability.to_bits());
            }
        }
    };
}

loaded_equals_compiled!(the_imported_bundle_loads_and_agrees, xgboost, "imported-xgboost-binary");
loaded_equals_compiled!(the_trained_bundle_loads_and_agrees, gbdt, "binary-gbdt");

/// Loaded, the imported model computes XGBoost's margins too, and refuses the rows that the
/// compiled module refuses.
#[test]
fn the_loaded_model_computes_xgboosts_margins() {
    let loaded = load("imported-xgboost-binary");
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/import/xgboost-binary.reference.json");
    let reference: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let rows = reference["rows"].as_array().unwrap();
    let margins = reference["margin_bits"].as_array().unwrap();
    let (mut same, mut refused) = (0, 0);
    for (row, margin) in rows.iter().zip(margins) {
        let want = u32::try_from(margin[0].as_u64().unwrap()).unwrap();
        let record = Record::from_json(row).unwrap();
        let at_run_time = loaded
            .records_table(std::slice::from_ref(&record), &[])
            .and_then(|table| loaded.outputs(&table));
        let values: [FieldValue<'_>; xgboost::N_FIELDS] = std::array::from_fn(|i| match row[xgboost::FIELDS[i].name].as_f64() {
            Some(x) => FieldValue::Float(x),
            None => FieldValue::Missing,
        });
        let compiled = xgboost::Input::from_values(&values).and_then(|input| xgboost::features(&input));
        match (at_run_time, compiled) {
            (Ok(z), Ok(x)) => {
                assert_eq!(z.data[0].to_bits(), want, "{row}");
                assert_eq!(xgboost::outputs(&x)[0].to_bits(), want, "{row}");
                same += 1;
            }
            (Err(_), Err(_)) => refused += 1,
            (z, x) => panic!("loaded {z:?}, compiled {x:?}, row {row}"),
        }
    }
    assert!(same >= 60 && refused > 0, "{same} margins, {refused} refused");
}
