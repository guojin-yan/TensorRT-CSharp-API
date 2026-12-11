"""Cross-language canonicalization vectors; no model/runtime dependencies."""
import unittest
from contract import canonical_json, parse_json


class CanonicalizationTests(unittest.TestCase):
    def test_equivalent_numbers_and_order(self):
        a = parse_json('{"z":-0.0,"b":[1.00,1e3,1.2300e-2],"a":"中文/\\n"}')
        self.assertEqual(canonical_json(a), '{"a":"中文/\\n","b":[1,1000,0.0123],"z":0}'.encode())

    def test_ordinal_utf16_order(self):
        self.assertEqual(canonical_json({"\ue000": 1, "\U00010000": 2}),
                         '{"\U00010000":2,"\ue000":1}'.encode())

    def test_reject_duplicates_nonfinite_limits_and_surrogates(self):
        for value in ('{"a":1,"a":2}', '{"a":{"b":1,"b":2}}', 'NaN', 'Infinity'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                canonical_json(parse_json(value))
        for value in (float("inf"), parse_json('1e1025'), "\ud800", [[[[1]]]] * 1048576):
            with self.subTest(kind=type(value).__name__), self.assertRaises((ValueError, UnicodeError)):
                canonical_json(value)


if __name__ == "__main__":
    unittest.main()
