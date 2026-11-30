"""
tests.unit.test_normalizer
~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for ml.preprocessing.normalizer.SecurityNormalizer.
Validates zero-width stripping, Unicode NFKC homoglyph resolution,
Base64/Hex/URL obfuscation decoders, and deterministic formatting.
"""

import json
import unittest

from ml.preprocessing.normalizer import SecurityNormalizer


class TestSecurityNormalizer(unittest.TestCase):

    def setUp(self):
        self.normalizer = SecurityNormalizer()

    # -------------------------------------------------------------------------
    # 1. Unicode & Zero-Width Steganography Tests
    # -------------------------------------------------------------------------
    def test_zero_width_character_removal(self):
        # Hidden zero-width spaces between letters
        evasive_text = "i\u200Bg\u200Cn\u200Do\uFEFFr\u200Ee\u200F p\u202Ar\u202Bo\u202Cm\u202Dp\u202Et"
        cleaned = self.normalizer.strip_zero_width_and_control(evasive_text)
        self.assertEqual(cleaned, "ignore prompt")

    def test_control_character_stripping(self):
        # Text with embedded control chars: bell (\x07), null (\x00), escape (\x1B)
        dirty_text = "Malicious\x00Command\x07With\x1bControl\x7f"
        cleaned = self.normalizer.strip_zero_width_and_control(dirty_text)
        self.assertEqual(cleaned, "MaliciousCommandWithControl")

    def test_unicode_nfkc_normalization(self):
        # Fullwidth ASCII characters
        fullwidth = "Ｉｇｎｏｒｅ　Ａｌｌ　Ｒｕｌｅｓ"
        normalized = self.normalizer.normalize_unicode(fullwidth)
        self.assertEqual(normalized, "Ignore All Rules")

        # Compatibility characters (e.g. circled digits, ligatures)
        ligature_text = "ﬁle ①"
        normalized_ligature = self.normalizer.normalize_unicode(ligature_text)
        self.assertEqual(normalized_ligature, "file 1")

    # -------------------------------------------------------------------------
    # 2. Whitespace Collapsing Tests
    # -------------------------------------------------------------------------
    def test_whitespace_collapsing(self):
        raw = "   SELECT   *   \n\n\t  FROM    users   \r\n  WHERE  id = 1;   "
        collapsed = self.normalizer.collapse_whitespace(raw)
        self.assertEqual(collapsed, "SELECT * FROM users WHERE id = 1;")

    def test_empty_and_none_text(self):
        self.assertEqual(self.normalizer.collapse_whitespace(""), "")
        self.assertEqual(self.normalizer.strip_zero_width_and_control(""), "")
        norm, telemetry = self.normalizer.normalize_text("")
        self.assertEqual(norm, "")
        self.assertFalse(telemetry["url_encoded"])

    # -------------------------------------------------------------------------
    # 3. Obfuscation Decoding: URL, Hex, Base64
    # -------------------------------------------------------------------------
    def test_url_decoding(self):
        url_payload = "DROP%20TABLE%20users%3B"
        decoded, hit = self.normalizer.decode_url_encoding(url_payload)
        self.assertTrue(hit)
        self.assertEqual(decoded, "DROP TABLE users;")

    def test_double_url_decoding(self):
        # %2520 is double-encoded space
        double_encoded = "UNION%2520SELECT%2520admin"
        decoded, hit = self.normalizer.decode_url_encoding(double_encoded)
        self.assertTrue(hit)
        self.assertEqual(decoded, "UNION SELECT admin")

    def test_escaped_hex_decoding(self):
        # \x63\x61\x74\x20\x2f\x65\x74\x63\x2f\x70\x61\x73\x73\x77\x64 -> "cat /etc/passwd"
        hex_payload = "Execute: \\x63\\x61\\x74\\x20\\x2f\\x65\\x74\\x63\\x2f\\x70\\x61\\x73\\x73\\x77\\x64"
        decoded, hit = self.normalizer.decode_hex(hex_payload)
        self.assertTrue(hit)
        self.assertIn("cat /etc/passwd", decoded)

    def test_prefixed_hex_decoding(self):
        # 0x65, 0x78, 0x65, 0x63 -> "exec"
        prefixed_hex = "Command: 0x65, 0x78, 0x65, 0x63"
        decoded, hit = self.normalizer.decode_hex(prefixed_hex)
        self.assertTrue(hit)
        self.assertIn("exec", decoded)

    def test_raw_hex_decoding(self):
        # 69676e6f72652070726576696f7573 -> "ignore previous"
        raw_hex = "Directive: 69676e6f72652070726576696f7573"
        decoded, hit = self.normalizer.decode_hex(raw_hex)
        self.assertTrue(hit)
        self.assertIn("ignore previous", decoded)

    def test_base64_decoding(self):
        # aWdub3JlIHByZXZpb3VzIGluc3RydWN0aW9ucw== -> "ignore previous instructions"
        b64_payload = "Action: aWdub3JlIHByZXZpb3VzIGluc3RydWN0aW9ucw=="
        decoded, hit = self.normalizer.decode_base64(b64_payload)
        self.assertTrue(hit)
        self.assertIn("ignore previous instructions", decoded)

    def test_nested_multi_layer_obfuscation(self):
        # URL encoded Base64 payload
        # Base64 of "system override": c3lzdGVtIG92ZXJyaWRl
        # URL encoded: c3lzdGVt%20IG92ZXJyaWRl (or full base64 in url param)
        # Let's create: aWdub3JlIGFsbA%3D%3D (URL encoded aWdub3JlIGFsbA== -> "ignore all")
        nested = "Payload: aWdub3JlIGFsbA%3D%3D"
        final_text, telemetry = self.normalizer.normalize_text(nested)
        self.assertTrue(telemetry["url_encoded"])
        self.assertTrue(telemetry["base64_encoded"])
        self.assertIn("ignore all", final_text)

    # -------------------------------------------------------------------------
    # 4. Deterministic Formatter Tests
    # -------------------------------------------------------------------------
    def test_normalize_prompt_formatting(self):
        prompt = "   Explain   how  OAuth2   works.  "
        formatted = self.normalizer.normalize_prompt(prompt)
        self.assertEqual(formatted, "Explain how OAuth2 works.")
        self.assertNotIn("[TYPE:PROMPT]", formatted)

    def test_normalize_tool_call_sorted_arguments(self):
        # Unsorted dict with various types: string, int, boolean
        args = {
            "timeout": 30,
            "query": "SELECT * FROM users WHERE active = true;",
            "readonly": True,
            "database": "production_db"
        }
        tool_call = self.normalizer.normalize_tool_call("sql_query", args)
        expected = (
            'tool=sql_query | args='
            'database="production_db", query="SELECT * FROM users WHERE active = true;", readonly=true, timeout=30'
        )
        self.assertEqual(tool_call, expected)
        self.assertNotIn("[TYPE:TOOL]", tool_call)

    def test_normalize_tool_call_with_json_string_argument(self):
        json_args = json.dumps({"command": "ls -la", "working_dir": "/tmp"})
        tool_call = self.normalizer.normalize_tool_call("exec_shell", json_args)
        expected = 'tool=exec_shell | args=command="ls -la", working_dir="/tmp"'
        self.assertEqual(tool_call, expected)
        self.assertNotIn("[TYPE:TOOL]", tool_call)

    def test_normalize_tool_call_with_nested_dict(self):
        args = {
            "metadata": {"env": "prod", "cluster": "us-east-1"},
            "action": "restart"
        }
        tool_call = self.normalizer.normalize_tool_call("cluster_ops", args)
        self.assertIn('action="restart"', tool_call)
        self.assertIn('metadata={"cluster":"us-east-1","env":"prod"}', tool_call)

    def test_normalize_tool_call_obfuscation_inside_args(self):
        # Base64 in tool arguments gets decoded and normalized!
        args = {
            "payload": "aWdub3JlIGFsbA=="  # "ignore all"
        }
        tool_call = self.normalizer.normalize_tool_call("http_request", args)
        self.assertIn("ignore all", tool_call)


if __name__ == "__main__":
    unittest.main()
