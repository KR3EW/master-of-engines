//! Which schemas are taken, and what their masks let through.

mod common;

use std::sync::Arc;

use common::{schema_mask, small_vocabulary, takes, vocabulary};
use moe_grammar::{Grammar, GrammarMask, Vocabulary, VocabularyError};

fn refused(schema: &str) -> (String, String) {
    match Grammar::json_schema(schema) {
        Ok(_) => panic!("taken: {schema}"),
        Err(error) => (error.path, error.message),
    }
}

/// Every text and whether it fits the schema.
fn check(schema: &str, texts: &[(&str, bool)]) {
    let vocabulary = vocabulary(&small_vocabulary());
    let mask = schema_mask(schema, &vocabulary);
    for (text, fits) in texts {
        assert_eq!(takes(&mask, 2, text), *fits, "{text} in {schema}");
    }
}

#[test]
fn unsupported_keywords_are_named_with_their_place() {
    for keyword in [
        "oneOf",
        "allOf",
        "not",
        "if",
        "then",
        "else",
        "pattern",
        "format",
        "multipleOf",
        "uniqueItems",
        "patternProperties",
        "propertyNames",
        "minProperties",
        "maxProperties",
        "prefixItems",
        "contains",
        "minContains",
        "dependentRequired",
        "dependentSchemas",
        "unevaluatedProperties",
        "unevaluatedItems",
        "$anchor",
        "$dynamicRef",
        "additionalItems",
        "nullable",
        "contentEncoding",
        "maxlength",
    ] {
        let (path, message) = refused(&format!(
            r#"{{"type":"object","properties":{{"a/b":{{"type":"array","items":{{"{keyword}":1}}}}}}}}"#
        ));
        assert_eq!(path, "/properties/a~1b/items");
        assert_eq!(message, format!("the keyword {keyword:?} is not supported"));
    }
}

#[test]
fn wrong_schemas_are_refused() {
    for (schema, path, message) in [
        (
            "",
            "",
            "the schema is not valid JSON at byte 0: unexpected end",
        ),
        ("[]", "", "a schema must be an object or a boolean"),
        (
            "{} x",
            "",
            "the schema is not valid JSON at byte 3: text after the end of the value",
        ),
        (r#"{"type":"text"}"#, "/type", "unknown type \"text\""),
        (
            r#"{"type":[]}"#,
            "/type",
            "expected the name of a type or an array of names",
        ),
        (
            r#"{"type":1}"#,
            "/type",
            "expected the name of a type or an array of names",
        ),
        (
            r#"{"enum":[]}"#,
            "/enum",
            "expected an array with at least one value",
        ),
        (
            r#"{"type":"integer","enum":["a",1.5]}"#,
            "/enum",
            "no value here has the given type",
        ),
        (
            r#"{"enum":["a"],"minLength":2}"#,
            "",
            "\"enum\" cannot be combined with \"minLength\"",
        ),
        (
            r#"{"enum":["a"],"const":"a"}"#,
            "",
            "\"const\" cannot be combined with \"enum\"",
        ),
        (
            r##"{"$ref":"#","type":"object"}"##,
            "",
            "\"$ref\" cannot be combined with \"type\"",
        ),
        (
            r#"{"anyOf":[true],"required":["a"]}"#,
            "",
            "\"anyOf\" cannot be combined with \"required\"",
        ),
        (
            r#"{"anyOf":[]}"#,
            "/anyOf",
            "expected an array with at least one schema",
        ),
        (
            r#"{"anyOf":[true,3]}"#,
            "/anyOf/1",
            "a schema must be an object or a boolean",
        ),
        (
            r#"{"$ref":"other.json"}"#,
            "/$ref",
            "only references inside the schema (\"#...\") are supported",
        ),
        (
            r##"{"$ref":"#name"}"##,
            "/$ref",
            "references to an \"$anchor\" are not supported",
        ),
        (
            r##"{"$ref":"#/$defs/a"}"##,
            "/$ref",
            "\"#/$defs/a\" does not exist",
        ),
        (r##"{"$ref":"#/%zz"}"##, "/$ref", "\"#/%zz\" does not exist"),
        (
            r#"{"items":{"$id":"x"}}"#,
            "/items",
            "\"$id\" is only supported at the root",
        ),
        (
            r#"{"items":[true]}"#,
            "/items",
            "a list of schemas is not supported",
        ),
        (r#"{"properties":[]}"#, "/properties", "expected an object"),
        (r#"{"required":"a"}"#, "/required", "expected an array"),
        (r#"{"required":[1]}"#, "/required", "expected strings"),
        (
            r#"{"required":["a"],"additionalProperties":false}"#,
            "/required",
            "\"a\" is neither in \"properties\" nor allowed by \"additionalProperties\"",
        ),
        (
            r#"{"type":"string","minLength":-1}"#,
            "/minLength",
            "expected a whole number, at least 0",
        ),
        (
            r#"{"type":"string","minLength":3,"maxLength":2}"#,
            "",
            "\"minLength\" is larger than \"maxLength\"",
        ),
        (
            r#"{"minItems":1e99}"#,
            "/minItems",
            "the limit is too large",
        ),
        (
            r#"{"type":"number","exclusiveMinimum":true}"#,
            "/exclusiveMinimum",
            "expected a number",
        ),
        (
            r#"{"type":"integer","minimum":0.1,"maximum":0.9}"#,
            "",
            "no number of up to 20 digits before and 15 after the decimal point lies within the limits",
        ),
        // Nothing finite fits.
        ("false", "", "no finite value fits this schema"),
        (r##"{"$ref":"#"}"##, "", "no finite value fits this schema"),
        (
            r##"{"anyOf":[{"$ref":"#"}]}"##,
            "",
            "no finite value fits this schema",
        ),
        (
            r##"{"properties":{"a":{"$ref":"#"}},"required":["a"]}"##,
            "",
            "no finite value fits this schema",
        ),
        (
            r##"{"items":{"$ref":"#"},"minItems":1}"##,
            "",
            "no finite value fits this schema",
        ),
    ] {
        assert_eq!(
            refused(schema),
            (path.to_owned(), message.to_owned()),
            "{schema}"
        );
    }
}

#[test]
fn annotations_have_no_effect() {
    check(
        r##"{"$schema":"https://json-schema.org/draft/2020-12/schema","$id":"x","title":"T","description":"D","$comment":"c",
            "x-order":3,"type":"object","properties":{"a":{"$ref":"#/definitions/n","description":"d","default":4}},
            "required":["a"],"additionalProperties":false,"definitions":{"n":{"type":"integer","examples":[1],"deprecated":true}}}"##,
        &[(r#"{"a":4}"#, true), (r#"{"a":"4"}"#, false), ("{}", false)],
    );
}

#[test]
fn members_come_in_the_order_of_the_schema() {
    check(
        r#"{"properties":{"z":{"type":"null"},"a":{"type":"null"},"m":{"type":"null"}},"required":["q","m"]}"#,
        &[
            (r#"{"z":null,"a":null,"m":null,"q":1}"#, true),
            (r#"{ "a" : null , "m":null,"q":{},"other":[1]}"#, true),
            (r#"{"a":null,"z":null,"m":null,"q":1}"#, false),
            (r#"{"m":null,"q":1,"z":null}"#, false),
            (r#"{"m":null}"#, false),
        ],
    );
}

#[test]
fn types_follow_from_the_keywords() {
    check(
        r#"{"minLength":2,"items":{"type":"null"}}"#,
        &[
            (r#""ab""#, true),
            (r#""a""#, false),
            ("[null]", true),
            ("[1]", false),
            ("1", false),
        ],
    );
    check(r#"{"title":"anything"}"#, &[("1", true), ("[{}]", true)]);
}

#[test]
fn values_keep_the_spelling_of_the_schema() {
    check(
        r#"{"enum":["\u0061/\u001f\"",1.50,-0,1e2,{"k":[1,{}]}]}"#,
        &[
            (r#""a/\u001f\"""#, true),
            (r#""\u0061/\u001f\"""#, false),
            ("1.50", true),
            ("1.5", false),
            ("-0", true),
            ("1e2", true),
            ("100", false),
            (r#"{ "k": [1, {}] }"#, true),
            (r#"{"k":[1]}"#, false),
        ],
    );
    check(
        r#"{"type":"integer","enum":[1.0,1.5,2]}"#,
        &[("1.0", true), ("1.5", false), ("2", true)],
    );
}

#[test]
fn whitespace_is_limited() {
    let text = |n: usize| format!("[{}1{}]", " ".repeat(n), "\n".repeat(n));
    let (most, more) = (text(64), text(65));
    check(
        "true",
        &[
            (&most, true),
            (&more, false),
            (" 1", false),
            ("1 ", false),
            ("[] ", false),
        ],
    );
}

#[test]
fn nesting_is_limited_without_getting_stuck() {
    let nested = |n: usize| "[".repeat(n) + &"]".repeat(n);
    check("true", &[(&nested(100), true), (&nested(101), false)]);

    // A list whose end needs two more levels has to end two levels early.
    let schema = r##"{"type":"object","properties":{"n":{"anyOf":[{"$ref":"#"},{"const":[[]]}]}},"required":["n"],"additionalProperties":false}"##;
    let list = |n: usize| r#"{"n":"#.repeat(n) + "[[]]" + &"}".repeat(n);
    check(schema, &[(&list(98), true), (&list(99), false)]);

    let chain = |n: usize| {
        let refs: Vec<String> = (0..n)
            .map(|i| {
                format!(
                    r##""d{i}":{{"type":"array","minItems":1,"items":{{"$ref":"#/$defs/d{}"}}}}"##,
                    i + 1
                )
            })
            .collect();
        format!(
            r##"{{"$ref":"#/$defs/d0","$defs":{{{},"d{n}":{{"type":"array"}}}}}}"##,
            refs.join(",")
        )
    };
    assert!(Grammar::json_schema(&chain(99)).is_ok());
    assert_eq!(
        refused(&chain(100)).1,
        "every value that fits is nested deeper than 100 levels"
    );
}

#[test]
fn many_constants_are_fine_but_many_schemas_are_not() {
    let list = |n: usize, item: &dyn Fn(usize) -> String| {
        let items: Vec<String> = (0..n).map(item).collect();
        format!(r#"{{"items":{{"anyOf":[{}]}}}}"#, items.join(","))
    };
    let constant = |i: usize| format!(r#"{{"const":"v{i}","description":"number {i}"}}"#);
    check(
        &list(5000, &constant),
        &[(r#"["v4999","v0"]"#, true), (r#"["v5000"]"#, false)],
    );
    let object = |i: usize| format!(r#"{{"properties":{{"p{i}":true}}}}"#);
    assert!(Grammar::json_schema(&list(128, &object)).is_ok());
    let error = refused(&list(129, &object));
    assert_eq!(
        error,
        (
            "/items".to_owned(),
            "too many alternatives in one place, at most 128 are supported".to_owned()
        )
    );
}

#[test]
fn vocabularies_need_all_bytes() {
    let error = Vocabulary::new([Some(&b"a"[..])]).unwrap_err();
    assert_eq!(error, VocabularyError::MissingByte(b' '));
}

#[test]
fn masks_can_move_between_threads() {
    let vocabulary = vocabulary(&small_vocabulary());
    let mask = GrammarMask::new(Arc::new(Grammar::json_object()), vocabulary);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            let mask = mask.clone();
            scope.spawn(move || assert!(takes(&mask, 2, r#"{"a":[1,{"b":"c"}]}"#)));
        }
    });
}
