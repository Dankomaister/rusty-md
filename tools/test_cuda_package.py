"""Test pre-link packaging and rejection of mismatched inputs without CUDA."""
import struct
import unittest

from check_cuda_binary import MARKER, ptx_payload
from cuda_package import add_cubin


def example(ptx):
    # Version 2 has policy bits. Two kernel records use distinct metadata.
    sec = bytearray(struct.pack("<8sHHIHHHHQ", b"OXIDEART", 2, 32, 0, 8, 5, 1, 2, 3))
    sec += b"rusty-mdsm_89" + bytes(3 * 24)
    name = len(sec)
    sec += b"rusty_md.ptx"
    sec.extend(bytes(-len(sec) % 8))
    struct.pack_into("<H2xIIIH", sec, 45, 0x100, len(sec), len(ptx), name, 12)
    sec += ptx
    for i, symbol in enumerate((b"control", b"neighbors")):
        sec.extend(bytes(-len(sec) % 8))
        struct.pack_into("<HHQIH", sec, 69 + 24 * i, 1, 1, 51 + i, len(sec), len(symbol))
        sec += symbol
    sec.extend(bytes(-len(sec) % 8))
    struct.pack_into("<I", sec, 12, len(sec))
    return sec


class PackageTest(unittest.TestCase):
    def test_metadata_and_names_survive_alignment(self):
        for i in range(8):
            ptx = MARKER + b"8.5\n.target sm_89\n" + b"\n" * i
            for n in range(8):
                cubin = b"\x7fELF" + bytes(n)
                packed = add_cubin(example(ptx), cubin)
                self.assertEqual(ptx_payload(packed, cubin), ptx)
                self.assertEqual(struct.unpack_from("<Q", packed, 24), (3,))
                for j, symbol in enumerate((b"control", b"neighbors")):
                    record = struct.unpack_from("<HHQIH", packed, 93 + 24 * j)
                    self.assertEqual(record[:3], (1, 1, 51 + j))
                    start, size = record[3:]
                    self.assertEqual(start % 8, 0)
                    self.assertEqual(packed[start:start + size], symbol)

    def test_checks_both_payloads_and_entry_bounds(self):
        cubin = b"\x7fELF12"
        section = example(MARKER)
        packed = add_cubin(section, cubin)
        for expected in [None, b"\x7fELF13", b"bad"]:
            with self.assertRaises(ValueError):
                ptx_payload(packed, expected)
        with self.assertRaises(ValueError):
            ptx_payload(section, cubin)
        with self.assertRaises(ValueError):
            add_cubin(section, b"not ELF")
        with self.assertRaises(ValueError):
            add_cubin(section + bytes(8), cubin)
        for offset in (0, len(section), 2**32 - 1):
            struct.pack_into("<I", section, 69 + 12, offset)
            with self.assertRaises(ValueError):
                add_cubin(section, cubin)


if __name__ == "__main__":
    unittest.main()
