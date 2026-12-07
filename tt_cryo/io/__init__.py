"""Pure-Python/NumPy STAR, MRC2014, EER, TIFF, and gain I/O helpers."""

from .eer import (
    EER_COMPRESSION_7BIT,
    EER_COMPRESSION_8BIT,
    EER_COMPRESSION_VARBIT,
    EerHeader,
    FmIntPlan,
    load_gain_ref,
    parse_fmint,
    read_eer,
    read_eer_bf16_ds2,
    read_eer_header,
    read_tiff_movie,
    write_synthetic_eer,
)
from .mrc import MrcHeader, read_mrc, write_mrc
from .star import StarBlock, read_star, write_star

__all__ = [
    "EER_COMPRESSION_7BIT",
    "EER_COMPRESSION_8BIT",
    "EER_COMPRESSION_VARBIT",
    "EerHeader",
    "FmIntPlan",
    "MrcHeader",
    "StarBlock",
    "load_gain_ref",
    "parse_fmint",
    "read_eer",
    "read_eer_bf16_ds2",
    "read_eer_header",
    "read_mrc",
    "read_star",
    "read_tiff_movie",
    "write_mrc",
    "write_star",
    "write_synthetic_eer",
]
