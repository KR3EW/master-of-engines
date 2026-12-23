#!/usr/bin/env python3
"""Writes the two expert kernels of the prompt path in other shapes, to see what the compiler makes of them.

  variants.py <sources of a release> <directory>

`same` is the source as it is. `group4` and `group8` load four or eight blocks of activations of a
full tile together and multiply then; a tile that is not full keeps the old way. `groups` decides
that for every four blocks instead of the whole tile. `turned` puts the
decoded weights of the down-projection into workgroup memory in the order in which the matrix
register wants them. `always`, for the wide dense products, loads the next block of activations
without asking whether there is one: the last one again. Every shape computes the same bits.
"""
import re
import sys
from pathlib import Path

STEP = """            [[unroll]] for (uint i = 0u; i < FN; i++) { \\
                if (i < units) { \\
                    if (F_ON(b, t)) LOADA(i, (kslab0) + t * 16u, (b) * KDW + t * 16u); \\
                    [[unroll]] for (uint j = 0u; j < FM; j++) MMA(i, j); \\
                } \\
            } \\
"""


def grouped(source, size):
    full = f"""            if (units == FN) {{ \\
                [[unroll]] for (uint g = 0u; g < FN; g += {size}u) {{ \\
                    [[unroll]] for (uint i = g; i < g + {size}u; i++) LOADA(i, (kslab0) + t * 16u, (b) * KDW + t * 16u); \\
                    [[unroll]] for (uint i = g; i < g + {size}u; i++) {{ [[unroll]] for (uint j = 0u; j < FM; j++) MMA(i, j); }} \\
                }} \\
            }} else {{ \\
"""
    return once(source, STEP, full + STEP + "            } \\\n")


def groups(source):
    """Four blocks at a time where the tile has four more, one by one after that."""
    return once(source, STEP, """            [[unroll]] for (uint g = 0u; g < FN; g += 4u) { \\
                if (g + 4u <= units) { \\
                    [[unroll]] for (uint i = g; i < g + 4u; i++) LOADA(i, (kslab0) + t * 16u, (b) * KDW + t * 16u); \\
                    [[unroll]] for (uint i = g; i < g + 4u; i++) { [[unroll]] for (uint j = 0u; j < FM; j++) MMA(i, j); } \\
                } else { \\
                    [[unroll]] for (uint i = g; i < g + 4u; i++) { \\
                        if (i < units) { \\
                            LOADA(i, (kslab0) + t * 16u, (b) * KDW + t * 16u); \\
                            [[unroll]] for (uint j = 0u; j < FM; j++) MMA(i, j); \\
                        } \\
                    } \\
                } \\
            } \\
""")


NEXT = "if (t + AH - 1u < COLS / 16u) FETCH((kk + AH - 1u) % AH, t + AH - 1u)"


def turned(source):
    for old, new in (
        ("uint h_ = wslot_h + (t * 16u + lo16) * WP + j * 16u + hf * 8u; \\", "uint h_ = wslot_h + t * 16u + lo16 + (j * 16u + hf * 8u) * WSTR; \\"),
        ("PUT4(sw,h_,decoded_.x,decoded_.y); \\", "PUTC(h_, 0u, decoded_.x); PUTC(h_, 2u, decoded_.y); \\"),
        ("PUT4(sw,h_+4u,decoded_.z,decoded_.w); \\", "PUTC(h_, 4u, decoded_.z); PUTC(h_, 6u, decoded_.w); \\"),
        ("PUTF4(sw,h_,lo_); \\", "PUTF(h_, 0u, lo_); \\"),
        ("PUTF4(sw,h_+4u,hi_); \\", "PUTF(h_, 4u, hi_); \\"),
        ("coopMatLoad(fb[j], sw, (wslot_h + (j) * 16u + (t) * 16u * WP) >> 2u, WP >> 2u, gl_CooperativeMatrixLayoutRowMajor)",
         "coopMatLoad(fb[j], sw, (wslot_h + (j) * 16u * WSTR + (t) * 16u) >> 2u, WSTR >> 2u, gl_CooperativeMatrixLayoutColumnMajor)"),
        ("#define WAVE_DONE\n", """#define WAVE_DONE
#define AT(h) sw[(h) >> 2u][(h) & 3u]
#define PUTC(h, r, bits) { f16vec2 two_ = unpackFloat2x16(bits); AT((h) + (r) * WSTR) = two_.x; AT((h) + ((r) + 1u) * WSTR) = two_.y; }
#define PUTF(h, r, v) { f16vec4 four_ = f16vec4(v); [[unroll]] for (uint n_ = 0u; n_ < 4u; n_++) AT((h) + ((r) + n_) * WSTR) = four_[n_]; }
"""),
    ):
        source = once(source, old, new)
    return source


def once(source, old, new):
    if source.count(old) != 1:
        sys.exit(f"expected once: {old[:80]}")
    return source.replace(old, new)


def main():
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    found = {}
    for f in Path(sys.argv[1]).glob("*.glsl"):
        source = f.read_text()
        if NEXT in source:
            always = once(source, NEXT, "FETCH((kk + AH - 1u) % AH, min(t + AH - 1u, COLS / 16u - 1u))")
            for shape, text in (("same", source), ("always", always)):
                (out / f"wide-{shape}-{f.name.split('.')[0]}.glsl").write_text(text)
        cols = re.search(r"^#define COLS (\d+)u$", source, re.M)
        if "#define SGM" in source and STEP in source and "#define PACKED 1" in source and cols and "for (uint i = 0u; i < FN * FM; i++)" in source:
            mode = re.search(r"^#define MODE (\d)$", source, re.M)
            if mode and (mode[1] == "2" or "#define H128X 1" in source):
                found.setdefault("up" if mode[1] == "1" else "down", []).append((f.name, source))
    for side, kernels in found.items():
        for name, source in kernels:
            shapes = {"same": source, "group4": grouped(source, 4), "group8": grouped(source, 8), "groups": groups(source)}
            if side == "down" and "gl_CooperativeMatrixLayoutRowMajor)\n#else\n#define LOADB" not in source and "* WP) >> 2u" in source:
                shapes["turned"] = turned(source)
                shapes["turned-group4"] = grouped(shapes["turned"], 4)
            for shape, text in shapes.items():
                (out / f"{side}-{shape}-{name.split('.')[0]}.glsl").write_text(text)
                print(side, shape, name)


if __name__ == "__main__":
    main()
