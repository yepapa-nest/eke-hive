# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Eke Hive Authors
"""ctypes binding to libhive_decision.so (include/hive/decision/decision_capi.h)."""
from __future__ import annotations

import ctypes
import json
from dataclasses import dataclass
from typing import Sequence

import numpy as np


class _DecisionImage(ctypes.Structure):
    _fields_ = [
        ("token_row", ctypes.c_int32),
        ("soft_tokens", ctypes.c_int32),
        ("num_patches", ctypes.c_int32),
        ("grid_w", ctypes.c_int32),
        ("pixel_values", ctypes.POINTER(ctypes.c_float)),
        ("pos_xy", ctypes.POINTER(ctypes.c_int32)),
    ]


@dataclass
class PreparedImage:
    token_row: int
    soft_tokens: int
    num_patches: int
    grid_w: int
    pixel_values: np.ndarray  # contiguous float32 [num_patches, 768]
    pos_xy: np.ndarray        # contiguous int32   [num_patches, 2]


class DecisionEngine:
    def __init__(self, model_dir: str, lib_path: str, max_tokens: int = 16384, vram_limit_mb: int = 0, device: int = 0):
        self._lib = ctypes.CDLL(lib_path)
        self._bind()
        err = ctypes.create_string_buffer(1024)
        self._handle = self._lib.hive_decision_create(
            model_dir.encode("utf-8"),
            ctypes.c_int32(max_tokens),
            ctypes.c_int32(vram_limit_mb),
            ctypes.c_int32(device),
            err,
            ctypes.c_int32(len(err)),
        )
        if not self._handle:
            raise RuntimeError(f"hive_decision_create failed: {err.value.decode('utf-8', 'replace')}")
        self.info: dict = self._read_info()
        self.num_codes: int = int(self.info["num_codes"])
        self.max_tokens: int = int(self.info["max_tokens"])

    def _bind(self) -> None:
        L = self._lib
        L.hive_decision_create.argtypes = [
            ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32
        ]
        L.hive_decision_create.restype = ctypes.c_void_p
        L.hive_decision_destroy.argtypes = [ctypes.c_void_p]
        L.hive_decision_destroy.restype = None
        L.hive_decision_error.argtypes = [ctypes.c_void_p]
        L.hive_decision_error.restype = ctypes.c_char_p
        L.hive_decision_info.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
        L.hive_decision_info.restype = ctypes.c_int32
        L.hive_decision_forward.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(_DecisionImage),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
        ]
        L.hive_decision_forward.restype = ctypes.c_int32

    def _read_info(self) -> dict:
        n = self._lib.hive_decision_info(self._handle, None, 0)
        if n < 0:
            raise RuntimeError(self._last_error())
        buf = ctypes.create_string_buffer(n + 1)
        rc = self._lib.hive_decision_info(self._handle, buf, n + 1)
        if rc < 0:
            raise RuntimeError(self._last_error())
        return json.loads(buf.value.decode("utf-8"))

    def _last_error(self) -> str:
        msg = self._lib.hive_decision_error(self._handle)
        return msg.decode("utf-8", "replace") if msg else "unknown error"

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.hive_decision_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def forward(
        self,
        ids: np.ndarray,
        positions: np.ndarray,
        segments: np.ndarray,
        markers: np.ndarray,
        images: Sequence[PreparedImage] = (),
    ) -> np.ndarray:
        ids_c = np.ascontiguousarray(ids, dtype=np.int32)
        pos_c = np.ascontiguousarray(positions, dtype=np.int32)
        seg_c = np.ascontiguousarray(segments, dtype=np.int16)
        mrk_c = np.ascontiguousarray(markers, dtype=np.int32)
        n_tokens = int(ids_c.shape[0])
        n_markers = int(mrk_c.shape[0])
        out = np.empty((n_markers, self.num_codes), dtype=np.float32)

        c_imgs = None
        keepalive = []
        if images:
            arr_type = _DecisionImage * len(images)
            c_imgs = arr_type()
            for i, im in enumerate(images):
                pv = np.ascontiguousarray(im.pixel_values, dtype=np.float32)
                xy = np.ascontiguousarray(im.pos_xy, dtype=np.int32)
                keepalive.extend((pv, xy))
                c_imgs[i] = _DecisionImage(
                    token_row=int(im.token_row),
                    soft_tokens=int(im.soft_tokens),
                    num_patches=int(im.num_patches),
                    grid_w=int(im.grid_w),
                    pixel_values=pv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    pos_xy=xy.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )

        rc = self._lib.hive_decision_forward(
            self._handle,
            ids_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            pos_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            seg_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            ctypes.c_int32(n_tokens),
            mrk_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(n_markers),
            c_imgs,
            ctypes.c_int32(len(images)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc < 0:
            raise RuntimeError(self._last_error())
        return out
