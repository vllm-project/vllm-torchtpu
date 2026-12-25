# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the schema validator and task config parser of eval_json_schema.py.

The requests the client sends, the results file it writes and its gate are
tested through ``run_eval_flow.sh`` in ``test_run_eval_flow_cli.py``, against
an endpoint that answers. The last test here covers one that does not.
"""

from __future__ import annotations

import importlib
import json
import pathlib
import socket
import subprocess
import sys
import threading
from typing import Any
from unittest import mock

import pytest

from tests.scripts.conftest import chat_completion

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "scripts"
    / "vllm"
    / "benchmarking"
    / "eval_json_schema.py"
)
with mock.patch.object(sys, "path", [str(_SCRIPT.parent), *sys.path]):
    eval_json_schema = importlib.import_module("eval_json_schema")

# Nests without a depth bound, like structured_schemas/complex_ast.json.
_TREE_SCHEMA = {
    "$defs": {
        "Node": {"anyOf": [{"type": "number"}, {"$ref": "#/$defs/Tree"}]},
        "Tree": {
            "type": "object",
            "properties": {"left": {"$ref": "#/$defs/Node"}},
            "required": ["left"],
        },
    },
    "$ref": "#/$defs/Tree",
}


@pytest.mark.parametrize(
    ("schema", "value"),
    [
        pytest.param({"type": "integer"}, 7, id="integer"),
        pytest.param({"type": "number"}, 7.5, id="number"),
        pytest.param({"type": "boolean"}, True, id="boolean"),
        pytest.param({"type": "null"}, None, id="null"),
        pytest.param({"type": "string", "pattern": "^[a-z-]+$"}, "a-b", id="pattern"),
        pytest.param({"enum": ["a", "b"]}, "b", id="enum"),
        pytest.param({"minimum": 1, "maximum": 3}, 3, id="range"),
        pytest.param(
            {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": {"type": "string"},
            },
            ["a", "b"],
            id="array",
        ),
        pytest.param(
            {"type": "array", "maxItems": 0},
            [],
            id="empty_array_max_items_zero",
        ),
        pytest.param(
            {"type": "object", "properties": {"a": {"type": "string"}}},
            {"a": "x", "extra": 1},
            id="additional_property_allowed_by_default",
        ),
        pytest.param(_TREE_SCHEMA, {"left": {"left": 1}}, id="recursive_ref"),
    ],
)
def test_validator_accepts_a_value_that_satisfies_the_schema(schema, value):
    validator = eval_json_schema.SchemaValidator(schema)

    assert validator.check(json.dumps(value), "stop") is None


@pytest.mark.parametrize(
    ("schema", "value", "error"),
    [
        pytest.param(
            {"type": "integer"},
            True,
            "Expected JSON type integer, got bool",
            id="bool_is_not_an_integer",
        ),
        pytest.param(
            {"type": "integer"},
            7.5,
            "Expected JSON type integer, got float",
            id="float_is_not_an_integer",
        ),
        pytest.param(
            {"type": "integer"},
            1.0,
            "Expected JSON type integer, got float",
            id="integral_float_is_not_an_integer",
        ),
        pytest.param(
            {"type": "string", "pattern": "^[a-z-]+$"},
            "A b",
            "String 'A b' failed pattern '^[a-z-]+$'",
            id="pattern",
        ),
        pytest.param(
            {"enum": ["a", "b"]}, "c", "Value 'c' not in enum ['a', 'b']", id="enum"
        ),
        pytest.param({"minimum": 1}, 0, "0 < minimum 1", id="minimum"),
        pytest.param({"maximum": 3}, 4, "4 > maximum 3", id="maximum"),
        pytest.param(
            {"type": "array", "minItems": 2},
            ["a"],
            "Array length 1 < minItems 2",
            id="min_items",
        ),
        pytest.param(
            {"type": "array", "maxItems": 2},
            ["a", "b", "c"],
            "Array length 3 > maxItems 2",
            id="max_items",
        ),
        pytest.param(
            {"type": "array", "maxItems": 0},
            ["a"],
            "Array length 1 > maxItems 0",
            id="max_items_zero",
        ),
        pytest.param(
            {"items": {"type": "string"}},
            ["a", 1],
            "Item [1]: Expected JSON type string, got int",
            id="items",
        ),
        pytest.param(
            {"required": ["a", "b"]},
            {"a": 1},
            "Missing required property 'b'",
            id="required",
        ),
        pytest.param(
            {"properties": {"a": {"type": "string"}}},
            {"a": 1},
            "Property 'a': Expected JSON type string, got int",
            id="properties",
        ),
        pytest.param(
            {"properties": {"a": {}}, "additionalProperties": False},
            {"a": 1, "extra": 2},
            "Disallowed additional property 'extra'",
            id="additional_properties",
        ),
        pytest.param(
            _TREE_SCHEMA,
            {"left": {"left": "x"}},
            "Property 'left': Instance {'left': 'x'} matched none of anyOf",
            id="any_of_through_a_recursive_ref",
        ),
    ],
)
def test_validator_reports_the_first_violation(schema, value, error):
    validator = eval_json_schema.SchemaValidator(schema)

    assert validator.check(json.dumps(value), "stop") == error


@pytest.mark.parametrize(
    ("schema", "message"),
    [
        pytest.param(
            {"type": "string", "format": "email", "maxLength": 9},
            "Schema keywords ['format', 'maxLength'] at # are not checked by "
            "eval_json_schema.py",
            id="unchecked_keywords",
        ),
        pytest.param(
            {"properties": {"tags": {"type": "array", "uniqueItems": True}}},
            "Schema keywords ['uniqueItems'] at #/properties/tags are not checked",
            id="unchecked_keyword_in_a_property",
        ),
        pytest.param(
            {"anyOf": [{"type": "string"}, {"const": 1}]},
            "Schema keywords ['const'] at #/anyOf/1 are not checked",
            id="unchecked_keyword_in_any_of",
        ),
        pytest.param(
            {"$defs": {"A": {"multipleOf": 5}}},
            "Schema keywords ['multipleOf'] at #/$defs/A are not checked",
            id="unchecked_keyword_in_defs",
        ),
        pytest.param(
            {"items": [{"type": "integer"}]},
            "Schema at #/items is not an object",
            id="items_as_a_list",
        ),
        pytest.param(
            {"$ref": "#/$defs/Missing"},
            "$ref '#/$defs/Missing' at # does not name a '#/$defs/<name>' of this "
            "schema",
            id="unresolved_ref",
        ),
        pytest.param(
            {"$ref": "other.json#/$defs/A", "$defs": {"A": {}}},
            "$ref 'other.json#/$defs/A' at # does not name a '#/$defs/<name>' of "
            "this schema",
            id="non_local_ref",
        ),
        pytest.param(
            {"$ref": "#/$defs/A", "type": "object", "$defs": {"A": {}}},
            "Keywords beside $ref at # are not checked",
            id="keywords_beside_a_ref",
        ),
        pytest.param(
            {"type": ["string", "null"]},
            "type ['string', 'null'] at # is not one JSON type name",
            id="type_as_a_list",
        ),
        pytest.param(
            {"enum": [1, "a"]},
            "enum at # has members that are not strings",
            id="non_string_enum_member",
        ),
        pytest.param(
            {"additionalProperties": {"type": "string"}},
            "additionalProperties at # is not true or false",
            id="additional_properties_as_a_schema",
        ),
        pytest.param(
            {"pattern": "[unclosed"},
            "Invalid pattern '[unclosed' at #",
            id="invalid_regex_pattern",
        ),
        pytest.param(
            {"pattern": r"^[\S]+$"},
            r"Unsupported escape \S inside [...]",
            id="negated_whitespace_inside_char_class",
        ),
        pytest.param(
            {"pattern": r"^[\B]$"},
            r"Unsupported escape \B inside [...]",
            id="non_word_boundary_inside_char_class",
        ),
        pytest.param(
            {"pattern": r"^a\B*$"},
            r"Unsupported quantifier after \B",
            id="non_word_boundary_star_quantifier",
        ),
        pytest.param(
            {"pattern": r"^a\B+$"},
            r"Unsupported quantifier after \B",
            id="non_word_boundary_plus_quantifier",
        ),
        pytest.param(
            {"pattern": r"^a\B?$"},
            r"Unsupported quantifier after \B",
            id="non_word_boundary_question_quantifier",
        ),
        pytest.param(
            {"pattern": r"^a\B{1,2}$"},
            r"Unsupported quantifier after \B",
            id="non_word_boundary_brace_quantifier",
        ),
        pytest.param(
            {"pattern": r"^[\d--z]$"},
            "Invalid pattern",
            id="double_hyphen_after_digit_in_char_class",
        ),
        pytest.param(
            {"pattern": r"^[\d-a-z]$"},
            "Invalid pattern",
            id="hyphen_range_after_digit_in_char_class",
        ),
        pytest.param(
            {"pattern": r"^[+-\d]+$"},
            "Invalid pattern",
            id="hyphen_before_digit_in_char_class",
        ),
        pytest.param(
            {"pattern": r"^[\d-z]$"},
            "Invalid pattern",
            id="hyphen_after_digit_in_char_class",
        ),
        pytest.param(
            {"pattern": r"^[\s--z]$"},
            r"Unsupported '-' next to \s inside [...]",
            id="double_hyphen_after_whitespace_in_char_class",
        ),
        pytest.param(
            {"pattern": r"^[\s-a-z]$"},
            r"Unsupported '-' next to \s inside [...]",
            id="hyphen_range_after_whitespace_in_char_class",
        ),
        pytest.param(
            {"pattern": r"^[a-\s]$"},
            r"Unsupported '-' next to \s inside [...]",
            id="hyphen_before_whitespace_in_char_class",
        ),
        pytest.param(
            {"pattern": r"^[--\s]$"},
            r"Unsupported '-' next to \s inside [...]",
            id="double_hyphen_before_whitespace_in_char_class",
        ),
        pytest.param(
            {"pattern": r"^[\s--]$"},
            r"Unsupported '-' next to \s inside [...]",
            id="trailing_double_hyphen_after_whitespace_in_char_class",
        ),
        pytest.param(
            {"pattern": r"^\Aa$"},
            r"Unsupported escape \A",
            id="python_start_anchor_escape",
        ),
        pytest.param(
            {"pattern": r"^a\Z"},
            r"Unsupported escape \Z",
            id="python_end_anchor_escape",
        ),
        pytest.param(
            {"pattern": r"^[\A]$"},
            r"Unsupported escape \A",
            id="python_start_anchor_in_char_class",
        ),
        pytest.param(
            {"pattern": r"^[\Z]$"},
            r"Unsupported escape \Z",
            id="python_end_anchor_in_char_class",
        ),
        pytest.param(
            {"pattern": r"^[]a]$"},
            "Leading ']' in character class is not supported",
            id="leading_close_bracket_in_char_class",
        ),
        pytest.param(
            {"pattern": r"^[^]a]$"},
            "Leading ']' in character class is not supported",
            id="leading_close_bracket_in_negated_char_class",
        ),
        pytest.param(
            {"pattern": r"^[]$"},
            "Leading ']' in character class is not supported",
            id="empty_char_class",
        ),
        pytest.param(
            {"pattern": r"^[^]$"},
            "Leading ']' in character class is not supported",
            id="empty_negated_char_class",
        ),
        pytest.param(
            {"pattern": 123},
            "pattern at # must be a string",
            id="non_string_pattern",
        ),
        pytest.param(
            {"$ref": 123},
            "$ref at # must be a string",
            id="non_string_ref",
        ),
        pytest.param(
            {"enum": "ab"},
            "enum at # must be a list",
            id="enum_not_a_list",
        ),
        pytest.param(
            {"required": "a"},
            "required at # must be a list of strings",
            id="required_not_a_list",
        ),
        pytest.param(
            {"required": [1]},
            "required at # must be a list of strings",
            id="required_non_string_member",
        ),
        pytest.param(
            {"anyOf": {"type": "string"}},
            "anyOf at # must be a list",
            id="any_of_not_a_list",
        ),
        pytest.param(
            {"minimum": True},
            "minimum at # must be a finite number",
            id="minimum_is_bool",
        ),
        pytest.param(
            {"maximum": float("inf")},
            "maximum at # must be a finite number",
            id="maximum_is_infinite",
        ),
        pytest.param(
            {"minimum": float("nan")},
            "minimum at # must be a finite number",
            id="minimum_is_nan",
        ),
        pytest.param(
            {"minItems": -1},
            "minItems at # must be a non-negative integer",
            id="min_items_negative",
        ),
        pytest.param(
            {"minItems": True},
            "minItems at # must be a non-negative integer",
            id="min_items_is_bool",
        ),
        pytest.param(
            {"maxItems": -1},
            "maxItems at # must be a non-negative integer",
            id="max_items_negative",
        ),
        pytest.param(
            {"maxItems": True},
            "maxItems at # must be a non-negative integer",
            id="max_items_is_bool",
        ),
        pytest.param(
            {"maxItems": "2"},
            "maxItems at # must be a non-negative integer",
            id="max_items_is_string",
        ),
        pytest.param(
            {"minItems": 3, "maxItems": 2},
            "minItems (3) > maxItems (2) at #",
            id="min_items_exceeds_max_items",
        ),
        pytest.param(
            {"properties": []},
            "properties at # must be an object",
            id="properties_not_an_object",
        ),
        pytest.param(
            {"$defs": []},
            "$defs at # must be an object",
            id="defs_not_an_object",
        ),
    ],
)
def test_validator_refuses_a_schema_it_cannot_check(schema, message):
    with pytest.raises(ValueError) as excinfo:
        eval_json_schema.SchemaValidator(schema)

    assert message in str(excinfo.value)


@pytest.mark.parametrize(
    ("schema", "raw_json", "token"),
    [
        pytest.param(
            {"type": "number", "minimum": 1, "maximum": 10},
            "NaN",
            "NaN",
            id="top_level_nan",
        ),
        pytest.param(
            {"type": "number", "minimum": 1, "maximum": 10},
            "Infinity",
            "Infinity",
            id="top_level_infinity",
        ),
        pytest.param(
            {"type": "number", "minimum": 1, "maximum": 10},
            "-Infinity",
            "-Infinity",
            id="top_level_neg_infinity",
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {"limit": {"type": "number", "minimum": 1}},
            },
            '{"limit": NaN}',
            "NaN",
            id="nested_nan",
        ),
    ],
)
def test_validator_rejects_non_rfc_8259_constants(schema, raw_json, token):
    validator = eval_json_schema.SchemaValidator(schema)

    assert validator.check(raw_json, "stop") == f"Non-standard JSON constant {token!r}"


@pytest.mark.parametrize(
    ("pattern", "valid_value", "trailing_newline_value"),
    [
        pytest.param(
            "^[a-z0-9-]+$",
            "gateway-router",
            "gateway-router\n",
            id="service_slug",
        ),
        pytest.param(
            r"^[\w\d\s]{1,16}$",
            "1234567890123456",
            "1234567890123456\n",
            id="character_field_max_16",
        ),
        pytest.param(
            r"^\$$",
            "$",
            "$\n",
            id="escaped_dollar_then_anchor",
        ),
        pytest.param(
            r"^[$]+$",
            "$$",
            "$$\n",
            id="dollar_in_char_class_then_anchor",
        ),
    ],
)
def test_validator_enforces_ecma_end_anchor_without_trailing_newline(
    pattern, valid_value, trailing_newline_value
):
    validator = eval_json_schema.SchemaValidator({"type": "string", "pattern": pattern})

    assert validator.check(json.dumps(valid_value), "stop") is None
    error = validator.check(json.dumps(trailing_newline_value), "stop")
    assert error == f"String {trailing_newline_value!r} failed pattern {pattern!r}"


@pytest.mark.parametrize(
    ("pattern", "passing", "failing"),
    [
        pytest.param(
            r"^[\w]+$",
            ("Remus_123", "Jose"),
            ("é", "Rémus", "José", "٣"),
            id="word_in_char_class_is_ascii",
        ),
        pytest.param(
            r"^[\w\d\s]{1,16}$",
            ("Remus 42", "Jose_0", "foo\u00a0bar"),
            ("é", "Rémus", "José", "٣"),
            id="character_schema_word_digit_ascii_space_unicode",
        ),
        pytest.param(
            r"^\w+$",
            ("abc_9",),
            ("é", "Rémus", "José", "٣"),
            id="word_outside_char_class_is_ascii",
        ),
        pytest.param(
            r"^\d+$",
            ("0123456789",),
            ("٣", "a"),
            id="digit_outside_char_class_is_ascii",
        ),
        pytest.param(
            r"^\D+$",
            ("٣", "abc"),
            ("4",),
            id="non_digit_outside_char_class_is_ascii",
        ),
        pytest.param(
            r"^[\D]+$",
            ("٣", "abc"),
            ("4",),
            id="non_digit_inside_char_class_is_ascii",
        ),
        pytest.param(
            r"^\W+$",
            ("é", "٣", "-!"),
            ("a", "0", "_"),
            id="non_word_outside_char_class_is_ascii",
        ),
        pytest.param(
            r"^[\W]+$",
            ("é", "٣", "-!"),
            ("a", "0", "_"),
            id="non_word_inside_char_class_is_ascii",
        ),
        pytest.param(
            r"^abc\B",
            ("abcd", "abc0", "abc_"),
            ("abcé", "abc", "abc "),
            id="non_word_boundary_is_ascii",
        ),
        pytest.param(
            r"^(?!\B)$",
            (),
            ("", "a", "!", "ab"),
            id="negative_lookahead_non_word_boundary_rejects_empty",
        ),
        pytest.param(
            r"^\B$",
            ("",),
            ("a", "!", "ab"),
            id="non_word_boundary_matches_empty",
        ),
        pytest.param(
            r"^\B!$",
            ("!",),
            ("", "a!", "!a"),
            id="non_word_boundary_matches_leading_non_word",
        ),
        pytest.param(
            r"^\B\*$",
            ("*",),
            ("", "a*"),
            id="non_word_boundary_before_escaped_star",
        ),
        pytest.param(
            r"^\\B*$",
            ("\\", r"\B", r"\BB"),
            ("B", ""),
            id="escaped_backslash_before_quantified_B",
        ),
        pytest.param(
            r"^[\w\d\s]{1,16}$",
            ("Remus Lupin", "a\tb", "x\ufeffy"),
            ("Remus\x1c", "a\x1fb", "a\x85b"),
            id="whitespace_is_the_ecma_set",
        ),
        pytest.param(r"^\S+$", ("ab", "\x1c"), ("a b", "\ufeff"), id="non_whitespace"),
        pytest.param(
            r"^[-\s]+$",
            ("-", " ", "-\ufeff"),
            ("a", "\x85"),
            id="leading_edge_hyphen_next_to_whitespace",
        ),
        pytest.param(
            r"^[\s-]+$",
            ("-", " ", "-\ufeff"),
            ("a", "\x85"),
            id="trailing_edge_hyphen_next_to_whitespace",
        ),
        pytest.param(
            r"^[^-\s]+$",
            ("a", "\x85"),
            ("-", " ", "\ufeff"),
            id="leading_edge_hyphen_in_negated_whitespace_class",
        ),
        pytest.param(
            r"^[^\s-]+$",
            ("a", "\x85"),
            ("-", " ", "\ufeff"),
            id="trailing_edge_hyphen_in_negated_whitespace_class",
        ),
        pytest.param(
            r"^[a\-\s]+$",
            ("a", "-", " "),
            ("b",),
            id="escaped_hyphen_before_whitespace",
        ),
        pytest.param(
            r"^[\s\-a]+$",
            ("a", "-", " "),
            ("b",),
            id="escaped_hyphen_after_whitespace",
        ),
        pytest.param(
            r"^[\]a]$",
            ("]", "a"),
            ("b",),
            id="escaped_close_bracket_in_char_class",
        ),
        pytest.param(
            r"^[^\]a]$",
            ("b",),
            ("]", "a"),
            id="escaped_close_bracket_in_negated_char_class",
        ),
        pytest.param(
            r"^\\d$",
            (r"\d",),
            ("5",),
            id="escaped_backslash_before_d_stays_literal",
        ),
        pytest.param(
            r"^\\A$",
            (r"\A",),
            ("A",),
            id="escaped_backslash_before_A_stays_literal",
        ),
        pytest.param(
            r"^\\Z$",
            (r"\Z",),
            ("Z",),
            id="escaped_backslash_before_Z_stays_literal",
        ),
    ],
)
def test_validator_enforces_ecma_ascii_word_and_digit_classes(
    pattern, passing, failing
):
    validator = eval_json_schema.SchemaValidator({"type": "string", "pattern": pattern})

    for value in passing:
        assert validator.check(json.dumps(value), "stop") is None
    for value in failing:
        error = validator.check(json.dumps(value), "stop")
        assert error == f"String {value!r} failed pattern {pattern!r}"


@pytest.mark.parametrize(
    ("pattern", "passing", "failing"),
    [
        pytest.param(
            "^a.b$",
            ("a-b", "a b", "a\u00e9b"),
            ("a\nb", "a\rb", "a\u2028b", "a\u2029b"),
            id="dot_excludes_ecma_line_terminators",
        ),
        pytest.param("^[.]$", (".",), ("x", "\r"), id="dot_in_char_class_is_literal"),
        pytest.param(r"^a\.b$", ("a.b",), ("a-b",), id="escaped_dot_is_literal"),
    ],
)
def test_validator_enforces_ecma_dot(pattern, passing, failing):
    validator = eval_json_schema.SchemaValidator({"type": "string", "pattern": pattern})

    for value in passing:
        assert validator.check(json.dumps(value), "stop") is None
    for value in failing:
        error = validator.check(json.dumps(value), "stop")
        assert error == f"String {value!r} failed pattern {pattern!r}"


def test_validator_enforces_ecma_whitespace_outside_char_class():
    pattern = r"^\s+$"
    validator = eval_json_schema.SchemaValidator({"type": "string", "pattern": pattern})
    ecma_whitespace = (
        " ",
        "\t",
        "\n",
        "\r",
        "\v",
        "\f",
        "\u00a0",
        "\u1680",
        *(chr(codepoint) for codepoint in range(0x2000, 0x200B)),
        "\u2028",
        "\u2029",
        "\u202f",
        "\u205f",
        "\u3000",
        "\ufeff",
    )
    non_ecma_whitespace = ("\u001c", "\u001d", "\u001e", "\u001f", "\u0085")

    for ch in ecma_whitespace:
        assert validator.check(json.dumps(ch), "stop") is None
    for ch in non_ecma_whitespace:
        assert (
            validator.check(json.dumps(ch), "stop")
            == f"String {ch!r} failed pattern {pattern!r}"
        )


@pytest.mark.parametrize(
    ("pattern", "message"),
    [
        pytest.param(
            r"^x{,3}$",
            "Unsupported '{' that is not a {n}, {n,} or {n,m}",
            id="open_lower_brace_quantifier",
        ),
        pytest.param(
            r"^\a$",
            r"Unsupported escape \a",
            id="python_bell_escape",
        ),
        pytest.param(
            r"(?i)^admin$",
            "Unsupported group syntax (?...",
            id="inline_flag_group",
        ),
        pytest.param(
            r"^a++$",
            "Unsupported possessive quantifier",
            id="possessive_plus_quantifier",
        ),
        pytest.param(
            r"^(?>a+)$",
            "Unsupported group syntax (?...",
            id="atomic_group",
        ),
        pytest.param(
            r"^(?P<n>a)$",
            "Unsupported group syntax (?...",
            id="python_named_group",
        ),
        pytest.param(
            r"^(?#c)a$",
            "Unsupported group syntax (?...",
            id="python_comment_group",
        ),
        pytest.param(
            r"^(a)?\1b$",
            r"Unsupported escape \1",
            id="numbered_backreference",
        ),
        pytest.param(
            r"^a{4294967296}$",
            "Invalid pattern '^a{4294967296}$' at #",
            id="quantifier_overflow",
        ),
        pytest.param(
            r"^\01$",
            "Unsupported octal escape",
            id="octal_escape",
        ),
        pytest.param(
            r"^\x1$",
            r"Unsupported escape \x",
            id="short_hex_escape",
        ),
        pytest.param(
            r"^\u123$",
            r"Unsupported escape \u",
            id="short_unicode_escape",
        ),
        pytest.param(
            r"^\ud800$",
            "Unsupported surrogate escape",
            id="surrogate_unicode_escape",
        ),
        pytest.param(
            r"^[[a]$",
            "Invalid pattern '^[[a]$' at #",
            id="future_warning_nested_set",
        ),
    ],
)
def test_validator_rejects_python_only_and_unsupported_regex_constructs(
    pattern, message
):
    with pytest.raises(ValueError) as excinfo:
        eval_json_schema.SchemaValidator({"type": "string", "pattern": pattern})

    assert message in str(excinfo.value)


@pytest.mark.parametrize(
    ("pattern", "passing", "failing"),
    [
        pytest.param(r"^\x41$", ("A",), ("B",), id="hex_escape"),
        pytest.param(r"^\u0041$", ("A",), ("B",), id="unicode_escape"),
        pytest.param(r"^(?:a)+$", ("a", "aa"), ("b",), id="non_capturing_group"),
        pytest.param(r"^(?=a)[a-z]+$", ("abc",), ("bcd",), id="positive_lookahead"),
        pytest.param(r"^(?!a)[a-z]+$", ("bcd",), ("abc",), id="negative_lookahead"),
        pytest.param(r"^a+?b$", ("ab", "aaab"), ("b",), id="lazy_quantifier"),
    ],
)
def test_validator_accepts_supported_ecma_regex_constructs(pattern, passing, failing):
    validator = eval_json_schema.SchemaValidator({"type": "string", "pattern": pattern})

    for value in passing:
        assert validator.check(json.dumps(value), "stop") is None
    for value in failing:
        error = validator.check(json.dumps(value), "stop")
        assert error == f"String {value!r} failed pattern {pattern!r}"


@pytest.mark.parametrize(
    ("schema", "content"),
    [
        pytest.param(
            {"type": "array"}, "[" * 100_000 + "]" * 100_000, id="parser_overflow"
        ),
        pytest.param(
            _TREE_SCHEMA, '{"left": ' * 900 + "1" + "}" * 900, id="validator_overflow"
        ),
    ],
)
def test_validator_counts_a_too_deeply_nested_reply_invalid(schema, content):
    validator = eval_json_schema.SchemaValidator(schema)

    assert validator.check(content, "stop") == (
        "Completion nests too deeply to check (RecursionError)"
    )


def _write_task_config(tmp_path: pathlib.Path, config: Any) -> pathlib.Path:
    path = tmp_path / "task.yaml"
    path.write_text(json.dumps(config))
    return path


def test_load_cases_reads_inline_and_file_schemas_prompts_and_datasets(tmp_path):
    schema = {"type": "object", "required": ["name"]}
    (tmp_path / "schema.json").write_text(
        json.dumps({"structured_outputs": {"json": schema}})
    )
    records = [
        {
            "id": f"record-{i}",
            "conversations": [
                {"from": "gpt", "value": "ignored"},
                {"from": "human", "value": f"prompt {i}"},
            ],
        }
        for i in range(3)
    ]
    (tmp_path / "dataset.json").write_text(json.dumps(records))
    path = _write_task_config(
        tmp_path,
        {
            "cases": [
                {
                    "name": "from_files",
                    "max_tokens": 512,
                    "schema_path": "schema.json",
                    "dataset_path": "dataset.json",
                    "limit": 2,
                },
                {
                    "name": "inline",
                    "max_tokens": 64,
                    "schema": {"type": "string"},
                    "prompts": ["first", "second"],
                },
            ]
        },
    )

    from_files, inline = eval_json_schema.load_cases(path)

    sample = eval_json_schema.Sample
    assert (from_files.name, from_files.max_tokens) == ("from_files", 512)
    assert from_files.validator.schema == schema
    assert from_files.samples == (
        sample("record-0", "prompt 0"),
        sample("record-1", "prompt 1"),
    )
    assert (inline.name, inline.max_tokens) == ("inline", 64)
    assert inline.validator.schema == {"type": "string"}
    assert inline.samples == (sample("0", "first"), sample("1", "second"))


_CASE = {
    "name": "case",
    "max_tokens": 64,
    "schema": {"type": "string"},
    "prompts": ["prompt"],
}


@pytest.mark.parametrize(
    ("config", "message"),
    [
        pytest.param(
            [_CASE], "must be a mapping with one key, 'cases'", id="root_is_a_list"
        ),
        pytest.param(
            {"cases": [_CASE], "concurrency": 4},
            "must be a mapping with one key, 'cases'",
            id="second_top_level_key",
        ),
        pytest.param(
            {"cases": []}, "must be a mapping with one key, 'cases'", id="no_cases"
        ),
        pytest.param(
            {"cases": [{k: v for k, v in _CASE.items() if k != "max_tokens"}]},
            "Case 'case' needs 'max_tokens'",
            id="no_max_tokens",
        ),
        pytest.param(
            {"cases": [{k: v for k, v in _CASE.items() if k != "prompts"}]},
            "Case 'case' needs 'prompts'",
            id="no_prompts_key",
        ),
        pytest.param(
            {"cases": [{**_CASE, "prompts": []}]},
            "Case 'case' has no prompts",
            id="empty_prompts",
        ),
        pytest.param(
            {"cases": [{**_CASE, "limit": 0}]},
            "Case 'case' has no prompts",
            id="limit_leaves_no_prompts",
        ),
        pytest.param(
            {"cases": [{**_CASE, "schema_path": "schema.json"}]},
            "Case 'case' has unexpected keys ['schema']",
            id="schema_and_schema_path",
        ),
        pytest.param(
            {"cases": [{**_CASE, "temperature": 0.5}]},
            "Case 'case' has unexpected keys ['temperature']",
            id="unknown_key",
        ),
        pytest.param(
            {"cases": [_CASE, _CASE]},
            "Case names must be unique, got ['case', 'case']",
            id="duplicate_names",
        ),
        pytest.param(
            {"cases": [{**_CASE, "schema": {"format": "email"}}]},
            "Case 'case': Schema keywords ['format'] at # are not checked",
            id="uncheckable_schema",
        ),
        pytest.param(
            {"cases": [{**_CASE, "limit": -1}]},
            "Case 'case': limit must be a non-negative integer",
            id="negative_limit",
        ),
        pytest.param(
            {"cases": [{**_CASE, "limit": True}]},
            "Case 'case': limit must be a non-negative integer",
            id="bool_limit",
        ),
        pytest.param(
            {"cases": [{**_CASE, "max_tokens": 0}]},
            "Case 'case': max_tokens must be a positive integer",
            id="zero_max_tokens",
        ),
        pytest.param(
            {"cases": [{**_CASE, "max_tokens": True}]},
            "Case 'case': max_tokens must be a positive integer",
            id="bool_max_tokens",
        ),
    ],
)
def test_load_cases_rejects_a_malformed_task_config(tmp_path, config, message):
    (tmp_path / "schema.json").write_text(
        json.dumps({"structured_outputs": {"json": {"type": "string"}}})
    )
    path = _write_task_config(tmp_path, config)

    with pytest.raises(ValueError) as excinfo:
        eval_json_schema.load_cases(path)

    assert message in str(excinfo.value)


def test_load_cases_wraps_yaml_os_json_and_missing_human_errors(tmp_path):
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("cases:\n  - [unclosed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Failed to read task config"):
        eval_json_schema.load_cases(bad_yaml)

    with pytest.raises(ValueError, match="Failed to read task config"):
        eval_json_schema.load_cases(tmp_path / "missing.yaml")

    bad_schema_cfg = _write_task_config(
        tmp_path,
        {
            "cases": [
                {
                    "name": "bad_schema",
                    "max_tokens": 32,
                    "schema_path": "missing_schema.json",
                    "prompts": ["hi"],
                }
            ]
        },
    )
    with pytest.raises(ValueError, match="failed to read schema_path"):
        eval_json_schema.load_cases(bad_schema_cfg)

    bad_dataset = tmp_path / "bad_dataset.json"
    bad_dataset.write_text("{not json", encoding="utf-8")
    bad_dataset_cfg = _write_task_config(
        tmp_path,
        {
            "cases": [
                {
                    "name": "bad_dataset",
                    "max_tokens": 32,
                    "schema": {"type": "string"},
                    "dataset_path": "bad_dataset.json",
                }
            ]
        },
    )
    with pytest.raises(ValueError, match="Failed to read dataset"):
        eval_json_schema.load_cases(bad_dataset_cfg)

    no_human = tmp_path / "no_human.json"
    no_human.write_text(
        json.dumps(
            [{"id": "rec-0", "conversations": [{"from": "gpt", "value": "only"}]}]
        ),
        encoding="utf-8",
    )
    no_human_cfg = _write_task_config(
        tmp_path,
        {
            "cases": [
                {
                    "name": "no_human",
                    "max_tokens": 32,
                    "schema": {"type": "string"},
                    "dataset_path": "no_human.json",
                }
            ]
        },
    )
    with pytest.raises(ValueError, match="has no 'human' turn"):
        eval_json_schema.load_cases(no_human_cfg)


def _iter_array_schemas(schema: dict[str, Any]) -> list[dict[str, Any]]:
    arrays: list[dict[str, Any]] = []
    if schema.get("type") == "array":
        arrays.append(schema)
    for mapping_key in ("properties", "$defs"):
        for sub in schema.get(mapping_key, {}).values():
            if isinstance(sub, dict):
                arrays.extend(_iter_array_schemas(sub))
    for sub in schema.get("anyOf", []):
        if isinstance(sub, dict):
            arrays.extend(_iter_array_schemas(sub))
    items = schema.get("items")
    if isinstance(items, dict):
        arrays.extend(_iter_array_schemas(items))
    return arrays


def test_default_task_config_has_three_cases_and_bounds_every_array():
    default_path = _SCRIPT.parent / "task_configs" / "json_schema_default.yaml"
    cases = eval_json_schema.load_cases(default_path)

    assert [case.name for case in cases] == [
        "flat_json",
        "character_schema",
        "tool_call_arguments",
    ]
    assert sum(len(case.samples) for case in cases) == 24
    for case in cases:
        for array_schema in _iter_array_schemas(case.validator.schema):
            assert "maxItems" in array_schema, (
                f"Case '{case.name}' has an unbounded array schema: {array_schema}"
            )


def test_evaluate_raises_on_fatal_http_status(make_gateway):
    gateway = make_gateway(
        "",
        ["any-model"],
        chat_reply=lambda _: (500, {"error": "status-500"}),
    )
    case = eval_json_schema.SchemaCase(
        "case",
        eval_json_schema.SchemaValidator({"type": "string"}),
        32,
        (eval_json_schema.Sample("0", "hello"),),
    )

    with pytest.raises(RuntimeError, match="HTTP 500"):
        eval_json_schema.evaluate(gateway.url, "any-model", [case], api_key=None)


def test_evaluate_accepts_400_and_422_as_invalid_trials(make_gateway):
    codes = iter([400, 422, 200])

    def reply(_payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        code = next(codes)
        if code == 200:
            return chat_completion('"ok"')
        return code, {"error": f"bad-{code}"}

    gateway = make_gateway("", ["any-model"], chat_reply=reply)
    case = eval_json_schema.SchemaCase(
        "case",
        eval_json_schema.SchemaValidator({"type": "string"}),
        32,
        (
            eval_json_schema.Sample("0", "p0"),
            eval_json_schema.Sample("1", "p1"),
            eval_json_schema.Sample("2", "p2"),
        ),
    )

    trials = eval_json_schema.evaluate(
        gateway.url, "any-model", [case], api_key=None, concurrency=1
    )

    assert len(gateway.chat_requests) == 3
    assert [t.error for t in trials] == [
        'HTTP 400: {"error": "bad-400"}',
        'HTTP 422: {"error": "bad-422"}',
        None,
    ]


def test_evaluate_rejects_non_string_message_content(make_gateway):
    gateway = make_gateway(
        "",
        ["any-model"],
        chat_reply=lambda _: (
            200,
            {
                "choices": [
                    {
                        "message": {"content": ["not", "str"]},
                        "finish_reason": "stop",
                    }
                ]
            },
        ),
    )
    case = eval_json_schema.SchemaCase(
        "case",
        eval_json_schema.SchemaValidator({"type": "string"}),
        32,
        (eval_json_schema.Sample("0", "hello"),),
    )

    with pytest.raises(RuntimeError, match="Expected string or null content"):
        eval_json_schema.evaluate(gateway.url, "any-model", [case], api_key=None)


def test_evaluate_counts_a_too_deeply_nested_reply_invalid_and_continues(make_gateway):
    contents = iter(["[" * 100_000 + "]" * 100_000, "[]"])
    gateway = make_gateway(
        "", ["any-model"], chat_reply=lambda _: chat_completion(next(contents))
    )
    case = eval_json_schema.SchemaCase(
        "case",
        eval_json_schema.SchemaValidator({"type": "array"}),
        32,
        (eval_json_schema.Sample("0", "p0"), eval_json_schema.Sample("1", "p1")),
    )

    trials = eval_json_schema.evaluate(
        gateway.url, "any-model", [case], api_key=None, concurrency=1
    )

    assert [t.error for t in trials] == [
        "Completion nests too deeply to check (RecursionError)",
        None,
    ]


def test_evaluate_aborts_queued_trials_immediately_on_first_fatal_error(make_gateway):
    slow_started = threading.Event()
    release_slow = threading.Event()
    slow_done = threading.Event()
    seen_prompts: list[str] = []
    lock = threading.Lock()

    def reply(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        prompt = payload["messages"][0]["content"]
        with lock:
            seen_prompts.append(prompt)
        if prompt == "slow":
            slow_started.set()
            release_slow.wait(timeout=10.0)
            slow_done.set()
            return chat_completion('"ok"')
        slow_started.wait(timeout=5.0)
        return 401, {"error": "unauthorized"}

    gateway = make_gateway("", ["any-model"], chat_reply=reply)
    samples = (
        eval_json_schema.Sample("0", "slow"),
        eval_json_schema.Sample("1", "fail"),
        *(eval_json_schema.Sample(str(i), f"queued-{i}") for i in range(2, 12)),
    )
    case = eval_json_schema.SchemaCase(
        "case",
        eval_json_schema.SchemaValidator({"type": "string"}),
        32,
        samples,
    )
    try:
        with pytest.raises(RuntimeError, match="HTTP 401"):
            eval_json_schema.evaluate(
                gateway.url, "any-model", [case], api_key=None, concurrency=2
            )
        # slow_started is set while slow_done is still clear, proving evaluate()
        # returned without waiting for the in-flight slow request and without
        # dispatching the remaining queued prompts.
        assert slow_started.is_set()
        assert not slow_done.is_set()
        with lock:
            assert len(seen_prompts) < len(samples)
    finally:
        release_slow.set()


def test_evaluate_caps_in_flight_requests_at_concurrency(make_gateway):
    cap = 2
    in_flight = 0
    max_in_flight = 0
    over_cap = threading.Event()
    lock = threading.Lock()

    def reply(_payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        nonlocal in_flight, max_in_flight
        with lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            if in_flight > cap:
                over_cap.set()
        try:
            # Hold every request so a third concurrent request always overlaps
            # with the first two if evaluate() ignores concurrency.
            over_cap.wait(timeout=0.2)
        finally:
            with lock:
                in_flight -= 1
        return chat_completion('"ok"')

    gateway = make_gateway("", ["any-model"], chat_reply=reply)
    case = eval_json_schema.SchemaCase(
        "case",
        eval_json_schema.SchemaValidator({"type": "string"}),
        32,
        tuple(eval_json_schema.Sample(str(i), f"p{i}") for i in range(6)),
    )

    trials = eval_json_schema.evaluate(
        gateway.url, "any-model", [case], api_key=None, concurrency=cap
    )

    assert len(trials) == 6
    assert all(t.error is None for t in trials)
    assert max_in_flight == cap


@pytest.mark.parametrize("bad_concurrency", [0, -1, True])
def test_evaluate_rejects_non_positive_concurrency(bad_concurrency):
    case = eval_json_schema.SchemaCase(
        "case",
        eval_json_schema.SchemaValidator({"type": "string"}),
        32,
        (eval_json_schema.Sample("0", "hello"),),
    )

    with pytest.raises(ValueError, match="concurrency must be a positive integer"):
        eval_json_schema.evaluate(
            "http://127.0.0.1:1",
            "any-model",
            [case],
            api_key=None,
            concurrency=bad_concurrency,
        )


@pytest.mark.parametrize("suffix", ["/v1", "/v1/", "/"])
def test_cli_normalizes_base_url_and_accepts_concurrency_flag(
    tmp_path, make_gateway, suffix
):
    gateway = make_gateway(
        "", ["any-model"], chat_reply=lambda _: chat_completion('"ok"')
    )
    output = tmp_path / "results_json_schema.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            "--base-url",
            f"{gateway.url}{suffix}",
            "--model",
            "any-model",
            "--task-config",
            str(_write_task_config(tmp_path, {"cases": [_CASE]})),
            "--concurrency",
            "1",
            "--output-json",
            str(output),
        ],
        capture_output=True,
        text=True,
    )

    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert len(gateway.chat_requests) == 1
    results = json.loads(output.read_text(encoding="utf-8"))
    assert results["results"]["json_schema"]["acc,none"] == 1.0


@pytest.mark.parametrize(
    ("extra_args", "error_substr"),
    [
        pytest.param(
            ["--base-url", "http://127.0.0.1:8000/v1/chat/completions"],
            "ERROR: Invalid --base-url:",
            id="v1_subroute_base_url",
        ),
        pytest.param(
            ["--base-url", "http://127.0.0.1:8000", "--concurrency", "0"],
            "ERROR: --concurrency must be a positive integer, got 0",
            id="zero_concurrency",
        ),
    ],
)
def test_cli_exits_1_without_results_on_invalid_flags(
    tmp_path, extra_args, error_substr
):
    output = tmp_path / "results_json_schema.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            *extra_args,
            "--model",
            "any-model",
            "--task-config",
            str(_write_task_config(tmp_path, {"cases": [_CASE]})),
            "--output-json",
            str(output),
        ],
        capture_output=True,
        text=True,
    )

    assert proc.returncode == 1
    assert error_substr in proc.stderr
    assert not output.exists()


def test_cli_exits_1_without_a_results_file_when_nothing_is_listening(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    output = tmp_path / "results_json_schema.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            "--base-url",
            f"http://127.0.0.1:{port}",
            "--model",
            "any-model",
            "--task-config",
            str(_write_task_config(tmp_path, {"cases": [_CASE]})),
            "--output-json",
            str(output),
        ],
        capture_output=True,
        text=True,
    )

    assert proc.returncode == 1
    (error_line,) = proc.stderr.splitlines()
    assert error_line.startswith("ERROR: Request for case 'case' sample '0' failed: ")
    assert "Connection refused" in error_line
    assert not output.exists()
