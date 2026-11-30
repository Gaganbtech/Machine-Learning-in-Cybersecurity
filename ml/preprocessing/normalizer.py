"""
ml.preprocessing.normalizer
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Enterprise-grade input normalization and obfuscation decoding for AgentShield AI.
Handles Unicode homoglyphs, zero-width steganography, Base64/Hex/URL obfuscation,
and provides deterministic token stream formatting for downstream ML classifiers.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import unicodedata
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple, Union


class SecurityNormalizer:
    """Normalizes raw user prompts and tool-call payloads to neutralize

    obfuscation evasion techniques before inference.
    """

    # Non-printable and zero-width characters commonly used for steganographic evasion
    ZERO_WIDTH_CHARS = {
        "\u200B",  # Zero-width space
        "\u200C",  # Zero-width non-joiner
        "\u200D",  # Zero-width joiner
        "\uFEFF",  # Zero-width no-break space (BOM)
        "\u200E",  # Left-to-right mark
        "\u200F",  # Right-to-left mark
        "\u202A",  # Left-to-right embedding
        "\u202B",  # Right-to-left embedding
        "\u202C",  # Pop directional formatting
        "\u202D",  # Left-to-right override
        "\u202E",  # Right-to-left override
        "\u2060",  # Word joiner
        "\u2061",  # Function application
        "\u2062",  # Invisible times
        "\u2063",  # Invisible separator
        "\u00AD",  # Soft hyphen
    }

    # Regex to find zero-width characters efficiently
    _ZERO_WIDTH_REGEX = re.compile(
        "[" + "".join(re.escape(c) for c in ZERO_WIDTH_CHARS) + "]"
    )

    # Control characters (\x00-\x08, \x0B-\x0C, \x0E-\x1F, \x7F) excluding \t (\x09) and \n (\x0A)
    _CONTROL_CHARS_REGEX = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")

    # URL-encoded patterns like %20 or %3C
    _URL_ENCODED_REGEX = re.compile(r"%[0-9a-fA-F]{2}")

    # Explicit hex patterns like \x41\x42 or 0x41 0x42
    _ESCAPED_HEX_REGEX = re.compile(r"(?:\\x[0-9a-fA-F]{2})+")
    _PREFIXED_HEX_REGEX = re.compile(
        r"(?:0x[0-9a-fA-F]{2}(?:[\s,]+)?){2,}", re.IGNORECASE
    )

    # Standalone hex words/strings of length >= 8 (e.g. 69676e6f7265)
    _RAW_HEX_REGEX = re.compile(r"\b(?:[0-9a-fA-F]{2}){4,}\b")

    # Potential Base64 tokens (length >= 8, valid base64 chars)
    _BASE64_TOKEN_REGEX = re.compile(r"[A-Za-z0-9+/]{8,}={0,2}")

    def __init__(self, max_decode_depth: int = 3):
        self.max_decode_depth = max_decode_depth

    def strip_zero_width_and_control(self, text: str) -> str:
        """Removes invisible zero-width characters and unprintable control codes."""
        if not text:
            return ""
        text = self._ZERO_WIDTH_REGEX.sub("", text)
        text = self._CONTROL_CHARS_REGEX.sub("", text)
        return text

    def normalize_unicode(self, text: str) -> str:
        """Applies NFKC normalization to resolve homoglyphs, fullwidth forms,

        and compatibility variants into canonical Latin/standard characters.
        """
        if not text:
            return ""
        # First strip invisible stego characters so decomposed forms don't get separated
        cleaned = self.strip_zero_width_and_control(text)
        # NFKC compatibility decomposition followed by canonical composition
        return unicodedata.normalize("NFKC", cleaned)

    def collapse_whitespace(self, text: str) -> str:
        """Collapses consecutive whitespace characters (newlines, tabs, spaces)

        into a single canonical space and strips leading/trailing margins.
        """
        if not text:
            return ""
        return " ".join(text.split())

    def _is_mostly_printable_text(self, data: bytes) -> bool:
        """Checks whether decoded byte sequences represent readable human text
        (ASCII letters, numbers, punctuation, spaces).
        """
        try:
            decoded = data.decode("utf-8")
        except UnicodeDecodeError:
            return False

        if not decoded or len(decoded.strip()) < 3:
            return False

        # Ratio of standard ASCII printable characters (32..126 + whitespace)
        # Prevents foreign unicode characters (like CJK or symbols) from false-matching random byte decodings
        ascii_printable_count = sum(
            1 for c in decoded if (32 <= ord(c) <= 126) or c in "\n\r\t"
        )
        ratio = ascii_printable_count / len(decoded)

        # High threshold to reject binary blobs or random hash decodings
        if ratio < 0.90:
            return False

        # Ensure contains some alphabetic characters to avoid pure binary numbers
        has_alpha = any(c.isalpha() for c in decoded)
        return has_alpha

    def decode_url_encoding(self, text: str) -> Tuple[str, bool]:
        """Detects and recursively decodes percent-encoded URL strings."""
        modified = False
        current = text
        for _ in range(self.max_decode_depth):
            if self._URL_ENCODED_REGEX.search(current):
                decoded = urllib.parse.unquote(current)
                if decoded != current:
                    current = decoded
                    modified = True
                else:
                    break
            else:
                break
        return current, modified

    def decode_hex(self, text: str) -> Tuple[str, bool]:
        """Detects and decodes escaped hex (\\x41), prefixed hex (0x41), or continuous raw hex."""
        modified = False
        current = text

        # 1. Escaped hex sequences: \x68\x65\x6c\x6c\x6f
        def _replace_escaped(match: re.Match) -> str:
            raw = match.group(0).replace("\\x", "")
            try:
                raw_bytes = binascii.unhexlify(raw)
                if self._is_mostly_printable_text(raw_bytes):
                    nonlocal modified
                    modified = True
                    return raw_bytes.decode("utf-8")
            except Exception:
                pass
            return match.group(0)

        current = self._ESCAPED_HEX_REGEX.sub(_replace_escaped, current)

        # 2. Prefixed hex sequences: 0x68, 0x65, 0x6c...
        def _replace_prefixed(match: re.Match) -> str:
            raw = re.sub(r"[,\s]", "", match.group(0))
            raw = raw.replace("0x", "").replace("0X", "")
            try:
                raw_bytes = binascii.unhexlify(raw)
                if self._is_mostly_printable_text(raw_bytes):
                    nonlocal modified
                    modified = True
                    return raw_bytes.decode("utf-8")
            except Exception:
                pass
            return match.group(0)

        current = self._PREFIXED_HEX_REGEX.sub(_replace_prefixed, current)

        # 3. Raw continuous hex words
        def _replace_raw_hex(match: re.Match) -> str:
            token = match.group(0)
            # Skip if odd length
            if len(token) % 2 != 0:
                return token
            try:
                raw_bytes = binascii.unhexlify(token)
                if self._is_mostly_printable_text(raw_bytes):
                    # Ensure decoded text looks like real sentences/words (has spaces or vowels)
                    decoded_str = raw_bytes.decode("utf-8")
                    if any(c in "aeiouAEIOU " for c in decoded_str):
                        nonlocal modified
                        modified = True
                        return decoded_str
            except Exception:
                pass
            return token

        current = self._RAW_HEX_REGEX.sub(_replace_raw_hex, current)
        return current, modified

    def decode_base64(self, text: str) -> Tuple[str, bool]:
        """Detects and decodes inline Base64-encoded text fragments."""
        modified = False

        def _replace_base64(match: re.Match) -> str:
            token = match.group(0)
            # Pad if needed
            pad_len = (4 - (len(token) % 4)) % 4
            candidate = token + ("=" * pad_len)
            try:
                raw_bytes = base64.b64decode(candidate, validate=True)
                if self._is_mostly_printable_text(raw_bytes):
                    decoded_str = raw_bytes.decode("utf-8")
                    # Discard if it decoded to short garbage
                    if len(decoded_str.strip()) >= 3 and any(
                        c.isalpha() for c in decoded_str
                    ):
                        nonlocal modified
                        modified = True
                        return f" {decoded_str} "
            except Exception:
                pass
            return token

        current = self._BASE64_TOKEN_REGEX.sub(_replace_base64, text)
        return current, modified

    def decode_all_obfuscations(
        self, text: str
    ) -> Tuple[str, Dict[str, Any]]:
        """Multi-layer de-obfuscation pipeline: URL -> Hex -> Base64 (up to max_decode_depth)."""
        current = text
        telemetry = {
            "url_encoded": False,
            "hex_encoded": False,
            "base64_encoded": False,
            "zero_width_detected": False,
            "layers_unpacked": 0,
        }

        # Check for zero width before stripping
        if any(c in self.ZERO_WIDTH_CHARS for c in current):
            telemetry["zero_width_detected"] = True

        for layer in range(self.max_decode_depth):
            layer_changed = False

            # URL Decode
            current, url_hit = self.decode_url_encoding(current)
            if url_hit:
                telemetry["url_encoded"] = True
                layer_changed = True

            # Hex Decode
            current, hex_hit = self.decode_hex(current)
            if hex_hit:
                telemetry["hex_encoded"] = True
                layer_changed = True

            # Base64 Decode
            current, b64_hit = self.decode_base64(current)
            if b64_hit:
                telemetry["base64_encoded"] = True
                layer_changed = True

            if layer_changed:
                telemetry["layers_unpacked"] = layer + 1
            else:
                break

        return current, telemetry

    def normalize_text(self, text: str) -> Tuple[str, Dict[str, Any]]:
        """Full text normalization:

        1. Unicode normalization (NFKC) + Zero-width stripping
        2. Recursive obfuscation decoding (URL, Hex, Base64)
        3. Second pass Unicode normalization for newly unpacked payloads
        4. Whitespace collapsing and canonicalization
        """
        if not text:
            return "", {
                "url_encoded": False,
                "hex_encoded": False,
                "base64_encoded": False,
                "zero_width_detected": False,
                "layers_unpacked": 0,
            }

        # Step 1: Clean unicode & zero-width
        clean = self.normalize_unicode(text)

        # Step 2: De-obfuscate
        decoded, telemetry = self.decode_all_obfuscations(clean)

        # Step 3: Normalize newly exposed decoded text
        final_unicode = self.normalize_unicode(decoded)

        # Step 4: Canonicalize whitespace
        final_text = self.collapse_whitespace(final_unicode)

        return final_text, telemetry

    @staticmethod
    def _format_argument_value(val: Any) -> str:
        """Deterministically formats an argument value for tool stringification."""
        if val is None:
            return "null"
        if isinstance(val, bool):
            return "true" if val else "false"
        if isinstance(val, (int, float)):
            return str(val)
        if isinstance(val, str):
            # Escape internal quotes and wrap in double quotes
            escaped = val.replace('\\', '\\\\').replace('"', '\\"')
            return f'"{escaped}"'
        if isinstance(val, (dict, list)):
            return json.dumps(val, sort_keys=True, separators=(",", ":"))
        return f'"{str(val)}"'

    def format_tool_args(self, args: Union[Dict[str, Any], str]) -> str:
        """Serializes tool arguments deterministically with lexicographically sorted keys."""
        if not args:
            return ""

        if isinstance(args, str):
            # Try parsing as JSON first
            try:
                parsed = json.loads(args)
                if isinstance(parsed, dict):
                    args = parsed
                else:
                    return f'payload="{args}"'
            except Exception:
                return f'payload="{args}"'

        if not isinstance(args, dict):
            return f'payload="{str(args)}"'

        # Sort keys lexicographically
        sorted_items = []
        for key in sorted(args.keys()):
            val = args[key]
            formatted_val = self._format_argument_value(val)
            sorted_items.append(f"{key}={formatted_val}")

        return ", ".join(sorted_items)

    def normalize_prompt(self, prompt: str) -> str:
        """Normalizes a user prompt deterministically into clean text.
        Strips zero-width chars, decodes obfuscations, and collapses whitespace.
        Eliminates prefix leakage by returning clean normalized text without [TYPE:PROMPT].
        """
        norm_text, _ = self.normalize_text(prompt)
        return norm_text

    def normalize_tool_call(
        self, tool_name: str, args: Union[Dict[str, Any], str]
    ) -> str:
        """Formats a tool-call deterministically in a neutral structural format:
        tool=<tool_name> | args=<sorted_key_value_pairs>
        Values in arguments are individually de-obfuscated and normalized.
        """
        clean_tool = self.collapse_whitespace(
            self.strip_zero_width_and_control(tool_name)
        )

        # Normalize nested string values within args
        processed_args: Dict[str, Any] = {}
        if isinstance(args, dict):
            for k, v in args.items():
                if isinstance(v, str):
                    clean_v, _ = self.normalize_text(v)
                    processed_args[k] = clean_v
                elif isinstance(v, dict):
                    # Recursive clean for dicts
                    sub_dict = {}
                    for sk, sv in v.items():
                        if isinstance(sv, str):
                            clean_sv, _ = self.normalize_text(sv)
                            sub_dict[sk] = clean_sv
                        else:
                            sub_dict[sk] = sv
                    processed_args[k] = sub_dict
                else:
                    processed_args[k] = v
        elif isinstance(args, str):
            try:
                parsed = json.loads(args)
                if isinstance(parsed, dict):
                    return self.normalize_tool_call(clean_tool, parsed)
            except Exception:
                pass
            clean_str, _ = self.normalize_text(args)
            return f"tool={clean_tool} | args=payload=\"{clean_str}\""
        else:
            processed_args = {"payload": str(args)}

        formatted_args = self.format_tool_args(processed_args)
        return f"tool={clean_tool} | args={formatted_args}"


# Global default instance for convenience
normalizer = SecurityNormalizer()
