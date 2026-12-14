//! `tabsmith::model!` is `tabsmith_macros::model!` behind one dependency: the same syntax,
//! the same options and the same module. A model imported from XGBoost and one that Tabsmith
//! trained compile through both and predict the same bits through both: the bits stored with
//! the bundle's examples and, for the imported model, XGBoost 3.4.1's own margins
//! (`fixtures/import/xgboost-binary.reference.json`).

use tabsmith::embedded::{FieldValue, InputError};

// Through `tabsmith`, which forwards with `$crate::embedded` as the path to tabsmith-embedded,
// with an option of each kind; the rule makes the module check its proof through that path too.
tabsmith::model!(xgboost, "../../fixtures/bundles/imported-xgboost-binary", kani);
tabsmith::model!(
    gbdt,
    "../../fixtures/bundles/binary-gbdt",
    tree_arrays,
    rule(hours_in_service in 0..=1000, _ within 2 sd => probability <= 0.82),
);

// The same bundles through tabsmith-macros, whose code names `::tabsmith_embedded`.
tabsmith_macros::model!(xgboost_macros, "../../fixtures/bundles/imported-xgboost-binary", kani);
tabsmith_macros::model!(gbdt_macros, "../../fixtures/bundles/binary-gbdt", tree_arrays);

fn read(path: &str) -> serde_json::Value {
    let path = format!("{}/../../fixtures/{path}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

/// A field's value in a JSON record, as `Input::from_values` takes it.
fn raw(value: &serde_json::Value) -> FieldValue<'_> {
    match value {
        serde_json::Value::Null => FieldValue::Missing,
        serde_json::Value::Bool(b) => FieldValue::Bool(*b),
        serde_json::Value::Number(n) => n.as_i64().map_or_else(|| FieldValue::Float(n.as_f64().unwrap()), FieldValue::Int),
        serde_json::Value::String(s) => FieldValue::Text(s),
        other => panic!("not a field's value: {other}"),
    }
}

/// The bundle's example records (`examples/input.json`), read into inputs, are the module's
/// `EXAMPLES`, and predict through `tabsmith` what they predict through tabsmith-macros and
/// what `examples/expected.json` stored for them, bit for bit.
macro_rules! stored_examples {
    ($test:ident, $m:ident, $direct:ident, $bundle:literal) => {
        #[test]
        fn $test() {
            let records = read(concat!("bundles/", $bundle, "/examples/input.json"));
            let expected = read(concat!("bundles/", $bundle, "/examples/expected.json"));
            let (records, expected) = (
                records["records"].as_array().unwrap(),
                expected["predictions"].as_array().unwrap(),
            );
            assert_eq!((records.len(), expected.len()), ($m::EXAMPLES.len(), $m::EXAMPLES.len()));
            for ((record, stored), example) in records.iter().zip(expected).zip(&$m::EXAMPLES) {
                let values: [FieldValue<'_>; $m::N_FIELDS] = std::array::from_fn(|i| raw(&record[$m::FIELDS[i].name]));
                let input = $m::Input::from_values(&values).unwrap();
                assert_eq!(&input, example);
                let p = $m::predict(&input).unwrap();
                let direct = $direct::predict(&$direct::Input::from_values(&values).unwrap()).unwrap();
                assert_eq!(p.label.as_str(), direct.label.as_str());
                assert_eq!(p.probability.to_bits(), direct.probability.to_bits());
                assert_eq!(p.label.as_str(), stored["label"].as_str().unwrap());
                assert_eq!(
                    p.probability.to_bits(),
                    stored["probability"].as_f64().unwrap().to_bits(),
                    "{record}"
                );
            }
            assert_eq!($m::BUNDLE_ID, $direct::BUNDLE_ID);
            assert_eq!($m::self_check(), Ok(()));
        }
    };
}

stored_examples!(
    imported_examples_predict_the_stored_bits,
    xgboost,
    xgboost_macros,
    "imported-xgboost-binary"
);
stored_examples!(trained_examples_predict_the_stored_bits, gbdt, gbdt_macros, "binary-gbdt");

#[test]
fn the_imported_model_computes_xgboosts_margins() {
    let reference = read("import/xgboost-binary.reference.json");
    let rows = reference["rows"].as_array().unwrap();
    let margins = reference["margin_bits"].as_array().unwrap();
    let (mut same, mut refused) = (0, 0);
    for (row, margin) in rows.iter().zip(margins) {
        let values: [FieldValue<'_>; xgboost::N_FIELDS] = std::array::from_fn(|i| raw(&row[xgboost::FIELDS[i].name]));
        let want = u32::try_from(margin[0].as_u64().unwrap()).unwrap();
        match xgboost::Input::from_values(&values).and_then(|input| xgboost::features(&input)) {
            Ok(x) => {
                assert_eq!(xgboost::outputs(&x)[0].to_bits(), want, "{row}");
                assert_eq!(xgboost_macros::outputs(&x)[0].to_bits(), want, "{row}");
                same += 1;
            }
            Err(e) => {
                let field = match e {
                    InputError::Missing { field } => field,
                    other => panic!("{other} for {row}"),
                };
                assert!(field == "humidity" || field == "voltage_drop", "{e}");
                refused += 1;
            }
        }
    }
    assert!(same >= 60 && refused > 0, "{same} margins, {refused} refused");
}

/// The compiler predicts through `tabsmith::model!` too.
const FIRST: f64 = match xgboost::predict(&xgboost::EXAMPLES[0]) {
    Ok(p) => p.probability,
    Err(_) => panic!("the first example is refused"),
};

#[test]
fn what_the_compiler_knows_is_the_same() {
    let p = std::hint::black_box(xgboost::EXAMPLES[0]);
    assert_eq!(FIRST.to_bits(), xgboost::predict(&p).unwrap().probability.to_bits());
    // Same values, and the same types: `tabsmith::embedded` is tabsmith-embedded.
    let bits = |b: [[f32; 2]; 1]| b.map(|[lo, hi]| [lo.to_bits(), hi.to_bits()]);
    assert_eq!(bits(xgboost::OUTPUT_BOUNDS), bits(xgboost_macros::OUTPUT_BOUNDS));
    assert_eq!(bits(gbdt::OUTPUT_BOUNDS), bits(gbdt_macros::OUTPUT_BOUNDS));
    assert_eq!(
        xgboost::PROBABILITY_BOUNDS.map(f64::to_bits),
        xgboost_macros::PROBABILITY_BOUNDS.map(f64::to_bits)
    );
    assert_eq!(xgboost::WORST_CASE, xgboost_macros::WORST_CASE);
    assert_eq!(gbdt::WORST_CASE, gbdt_macros::WORST_CASE);
    assert_eq!(gbdt::RULES, ["hours_in_service in 0..=1000, _ within 2 sd => probability <= 0.82"]);
    let refused = xgboost::Input { humidity: None, ..p };
    let error: tabsmith_embedded::InputError = xgboost::predict(&refused).unwrap_err();
    assert_eq!(error, InputError::Missing { field: "humidity" });
}
