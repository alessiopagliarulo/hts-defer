import hashlib

import numpy as np

from hts_defer.schema import Ruling

_DATA = [
    ("wireless bluetooth earbuds with charging case", "8518300000"),
    ("over-ear headphones with microphone", "8518300000"),
    ("portable bluetooth speaker waterproof", "8518220000"),
    ("lithium-ion battery pack power bank", "8507600020"),
    ("cotton t-shirt knitted short sleeve", "6109100012"),
    ("men's wool overcoat woven", "6201110000"),
    ("women's cotton knit sweater", "6110201000"),
    ("leather handbag with shoulder strap", "4202210000"),
    ("stainless steel vacuum insulated water bottle", "7323930000"),
    ("ceramic coffee mug dishwasher safe", "6912002300"),
    ("plastic storage container with lid", "3924100000"),
    ("wooden dining table oak", "9403600080"),
    ("office chair with wheels upholstered", "9401300000"),
    ("led desk lamp adjustable arm", "9405210040"),
    ("laptop computer 14 inch", "8471300100"),
    ("usb-c charging cable braided nylon", "8544423090"),
    ("running shoes rubber sole textile upper", "6404110000"),
    ("fresh frozen shrimp peeled", "0306170000"),
    ("roasted coffee beans whole", "0901210000"),
    ("dog chew toy rubber", "9503007000"),
]

RULINGS = [
    Ruling(ruling_id=f"N{i:03d}", description=d, hts10=h, text=f"The {d} is classified in {h}.")
    for i, (d, h) in enumerate(_DATA)
]


def fake_embed(texts: list[str], dim: int = 64) -> np.ndarray:
    """Hashing bag-of-words embedder: deterministic, no model needed."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for row, t in enumerate(texts):
        for w in t.lower().split():
            out[row, int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1
    return out
