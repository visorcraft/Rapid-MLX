# SPDX-License-Identifier: Apache-2.0
"""Fail-closed MongrelKV integration for Rapid-MLX.

Consumes the canonical ``mongrelkv`` and ``mongrelkv-mlx`` packages directly
(zero duplicated wire codec or MLX hydration code) to hydrate verified
``.mkkv`` v1/v2, ``MHSP`` v1/v2 (Qwen4), and ``CHSP`` v1/v2 (Cascade 3 /
Nemotron-H) pages into Rapid-MLX's MLX prompt caches while strictly isolating
RAM/radix/paged/disk prefix caches and HTTP response caches.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import errno
import hashlib
import inspect
import os
from pathlib import Path
import re
import stat
import sys
import threading
import time
from typing import Any

import numpy as np
from fastapi import HTTPException

try:
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache

    HAS_MLX = True
except ImportError:
    mx = None  # type: ignore[assignment]
    ArraysCache = None  # type: ignore[assignment,misc]
    CacheList = None  # type: ignore[assignment,misc]
    KVCache = None  # type: ignore[assignment,misc]
    RotatingKVCache = None  # type: ignore[assignment,misc]
    HAS_MLX = False

try:
    from mlx_vlm.models import cache as _vlm_cache
except ImportError:
    _vlm_cache = None

try:
    from .models.mlx_vlm_vendored import cache as _vendored_vlm_cache
except ImportError:
    _vendored_vlm_cache = None

_KV_CACHE_TYPES: tuple[type, ...] = tuple(
    t
    for t in (
        KVCache,
        getattr(_vlm_cache, "KVCache", None) if _vlm_cache is not None else None,
        getattr(_vendored_vlm_cache, "KVCache", None)
        if _vendored_vlm_cache is not None
        else None,
    )
    if t is not None
)
_ROTATING_KV_CACHE_TYPES: tuple[type, ...] = tuple(
    t
    for t in (
        RotatingKVCache,
        getattr(_vlm_cache, "RotatingKVCache", None)
        if _vlm_cache is not None
        else None,
        getattr(_vendored_vlm_cache, "RotatingKVCache", None)
        if _vendored_vlm_cache is not None
        else None,
    )
    if t is not None
)
_ARRAYS_CACHE_TYPES: tuple[type, ...] = tuple(
    t
    for t in (
        ArraysCache,
        getattr(_vlm_cache, "ArraysCache", None) if _vlm_cache is not None else None,
        getattr(_vendored_vlm_cache, "ArraysCache", None)
        if _vendored_vlm_cache is not None
        else None,
    )
    if t is not None
)
_CACHE_LIST_TYPES: tuple[type, ...] = tuple(
    t
    for t in (
        CacheList,
        getattr(_vlm_cache, "CacheList", None) if _vlm_cache is not None else None,
        getattr(_vendored_vlm_cache, "CacheList", None)
        if _vendored_vlm_cache is not None
        else None,
    )
    if t is not None
)


def _mro_matches_vlm_cache(entry: Any, cls_name: str) -> bool:
    for cls in type(entry).__mro__:
        if cls.__name__ == cls_name:
            mod = cls.__module__
            if mod == "mlx_vlm.models.cache" or mod.endswith(".mlx_vlm_vendored.cache"):
                return True
    return False


def _is_rotating_kv_cache(entry: Any) -> bool:
    return isinstance(entry, _ROTATING_KV_CACHE_TYPES) or _mro_matches_vlm_cache(
        entry, "RotatingKVCache"
    )


def _is_plain_kv_cache(entry: Any) -> bool:
    if _is_rotating_kv_cache(entry):
        return False
    return isinstance(entry, _KV_CACHE_TYPES) or _mro_matches_vlm_cache(
        entry, "KVCache"
    )


def _is_any_kv_cache(entry: Any) -> bool:
    return _is_plain_kv_cache(entry) or _is_rotating_kv_cache(entry)


def _is_arrays_cache(entry: Any) -> bool:
    return isinstance(entry, _ARRAYS_CACHE_TYPES) or _mro_matches_vlm_cache(
        entry, "ArraysCache"
    )


def _is_cache_list(entry: Any) -> bool:
    return isinstance(entry, _CACHE_LIST_TYPES) or _mro_matches_vlm_cache(
        entry, "CacheList"
    )

from .api.models import MongrelKVRequestOptions

try:
    from mongrelkv import (
        CHSP_MAGIC,
        HYBRID_ENVELOPE_BYTES,
        HYBRID_FLAG_RECURRENT_QUANT_BF16,
        HYBRID_FLAG_RECURRENT_QUANT_INT8_G32,
        HYBRID_STATE_PAGE_VERSION_V1,
        HYBRID_STATE_PAGE_VERSION_V2,
        MAX_DECODED_BYTES,
        MAX_HYBRID_PAGE_BYTES,
        MAX_MONGREL_KV_BLOB_BYTES,
        MHSP_INDEXER_RING_ENTRIES,
        MHSP_LAYER_TYPE_GDN,
        MHSP_LAYER_TYPE_MTP,
        MHSP_LAYER_TYPE_QSA,
        MHSP_MAGIC,
        MHSP_PRESENCE_CONV,
        MHSP_PRESENCE_GDN,
        MHSP_PRESENCE_INDEXER,
        MHSP_PRESENCE_KV,
        MLA_B512_HEAD_DIM,
        MLA_B512_ROT_DIM,
        SCOPE_LAYERS,
        SCOPE_TO_WIRE_ID,
        CascadeAttnLayer,
        CascadeHeader,
        CascadeKvType,
        CascadeMambaLayer,
        CascadeStatePage,
        HybridEnvelope,
        HybridRecurrentQuant,
        KvQuantKind,
        LoadedMongrelKVPage,
        MongrelKVCompatibilityError,
        MongrelKVError,
        MongrelKVPage,
        MongrelKVValidationError,
        Qwen4GdnState,
        Qwen4Header,
        Qwen4IndexerState,
        Qwen4KvType,
        Qwen4LayerRow,
        Qwen4LayerState,
        Qwen4StatePage,
        block_fwht_512_f32_last_dim,
        compute_mongrelkv_cache_key,
        dequantize_mkkv_layer_kv,
        encode_chsp,
        encode_hybrid_kv_tensor,
        encode_mhsp,
        encode_mkkv_v1,
        encode_mkkv_v2,
        expected_mkkv_layer_kv_lengths,
        extract_chat_system_prompt,
        fwht_f32_last_dim,
        is_mla_scope,
        load_mongrelkv_page,
        parse_mongrelkv_page,
        parse_mongrelkv_page_metadata,
        quantize_mkkv_layer_kv,
        rebase_partial_rope_keys,
        resolve_mongrelkv_page_path,
        validate_hybrid_kv_bytes,
        verify_effective_system_prompt,
        verify_local_model_base_fingerprint,
        verify_page_security,
    )
    if HAS_MLX:
        try:
            from mongrelkv_mlx import (
                MongrelKVHydrationResult,
                MongrelKVPageCache,
                prepare_and_hydrate_prompt_cache,
                warmup_mongrelkv_mlx,
            )
        except ImportError:
            from mongrelkv_mlx.hydrate import (
                MongrelKVHydrationResult,
                prepare_and_hydrate_prompt_cache,
            )
            MongrelKVPageCache = None
            warmup_mongrelkv_mlx = None
        try:
            from mongrelkv_mlx.hydrate import _infer_layer_rope_params
        except ImportError:
            _infer_layer_rope_params = None
        HAS_MONGRELKV = True
    else:
        MongrelKVHydrationResult = Any
        MongrelKVPageCache = None
        warmup_mongrelkv_mlx = None
        _infer_layer_rope_params = None
        prepare_and_hydrate_prompt_cache = None
        HAS_MONGRELKV = False
except ImportError:
    HAS_MONGRELKV = False
    CHSP_MAGIC = b"CHSP"
    HYBRID_ENVELOPE_BYTES = 152
    HYBRID_FLAG_RECURRENT_QUANT_BF16 = 0x0004
    HYBRID_FLAG_RECURRENT_QUANT_INT8_G32 = 0x0002
    HYBRID_STATE_PAGE_VERSION_V1 = 1
    HYBRID_STATE_PAGE_VERSION_V2 = 2
    MAX_DECODED_BYTES = 4 * 1024 * 1024 * 1024
    MAX_HYBRID_PAGE_BYTES = 1 * 1024 * 1024 * 1024
    MAX_MONGREL_KV_BLOB_BYTES = 1 * 1024 * 1024 * 1024
    MHSP_INDEXER_RING_ENTRIES = 64
    MHSP_LAYER_TYPE_GDN = 1
    MHSP_LAYER_TYPE_MTP = 3
    MHSP_LAYER_TYPE_QSA = 2
    MHSP_MAGIC = b"MHSP"
    MHSP_PRESENCE_CONV = 0x08
    MHSP_PRESENCE_GDN = 0x04
    MHSP_PRESENCE_INDEXER = 0x02
    MHSP_PRESENCE_KV = 0x01
    MLA_B512_HEAD_DIM = 576
    MLA_B512_ROT_DIM = 512
    SCOPE_LAYERS = {}
    SCOPE_TO_WIRE_ID = {}
    CascadeAttnLayer = None
    CascadeHeader = None
    CascadeKvType = None
    CascadeMambaLayer = None
    CascadeStatePage = None
    HybridEnvelope = None
    HybridRecurrentQuant = None
    KvQuantKind = None
    LoadedMongrelKVPage = None
    MongrelKVCompatibilityError = ValueError
    MongrelKVError = ValueError
    MongrelKVPage = None
    MongrelKVValidationError = ValueError
    Qwen4GdnState = None
    Qwen4Header = None
    Qwen4IndexerState = None
    Qwen4KvType = None
    Qwen4LayerRow = None
    Qwen4LayerState = None
    Qwen4StatePage = None
    block_fwht_512_f32_last_dim = None
    compute_mongrelkv_cache_key = None
    dequantize_mkkv_layer_kv = None
    encode_chsp = None
    encode_hybrid_kv_tensor = None
    encode_mhsp = None
    encode_mkkv_v1 = None
    encode_mkkv_v2 = None
    expected_mkkv_layer_kv_lengths = None
    extract_chat_system_prompt = None
    fwht_f32_last_dim = None
    is_mla_scope = None
    load_mongrelkv_page = None
    parse_mongrelkv_page = None
    parse_mongrelkv_page_metadata = None
    quantize_mkkv_layer_kv = None
    rebase_partial_rope_keys = None
    resolve_mongrelkv_page_path = None
    validate_hybrid_kv_bytes = None
    verify_effective_system_prompt = None
    verify_local_model_base_fingerprint = None
    verify_page_security = None
    MongrelKVHydrationResult = Any
    MongrelKVPageCache = None
    warmup_mongrelkv_mlx = None
    _infer_layer_rope_params = None
    prepare_and_hydrate_prompt_cache = None

MONGRELKV_SALT_PREFIX = "mongrelkv:"
STANDARD_SALT_PREFIX = "standard:"
MAX_HMAC_KEY_BYTES = 4096
GENERIC_GLOBAL_SCOPE = "generic_global"
GENERIC_MLA_SCOPE = "generic_mla"
MAX_GENERIC_GLOBAL_LAYERS = 64
DEFAULT_HYDRATED_CACHE_MAX_ENTRIES = 16
DEFAULT_HYDRATED_CACHE_MAX_BYTES = 2 * 1024 * 1024 * 1024
DEFAULT_PATH_META_CACHE_MAX_ENTRIES = 1024
DEFAULT_PATH_META_CACHE_MAX_BYTES = 16 * 1024 * 1024
_MAX_CONFIGURABLE_BYTE_LIMIT = min(1 << 40, sys.maxsize - 1)
_POSITIVE_INT_RE = re.compile(r"^[0-9]+$")
_BLOB_LIMIT_OVERRIDE_HINT = (
    "set MONGRELKV_MAX_BLOB_BYTES or pass max_blob_bytes=... to override"
)
_DECODED_LIMIT_OVERRIDE_HINT = (
    "set MONGRELKV_MAX_DECODED_BYTES or pass max_decoded_bytes=... to override"
)
_DISABLED_EFFORTS = frozenset({"none", "off"})
_DISABLED_THINKING_MODES = frozenset({"disabled", "off", "none"})
_BUDGET_KEYS = (
    "reasoning_max_tokens",
    "reasoning_budget",
    "reasoning_budget_tokens",
    "thinking_budget",
    "thinking_token_budget",
    "thinking_budget_tokens",
    "max_thinking_tokens",
    "budget_tokens",
)


def _resolve_positive_byte_limit(
    explicit: int | None,
    env_names: Sequence[str],
    default: int,
    *,
    param_name: str,
) -> int:
    """Resolve a positive byte cap from explicit kwarg > env var > default (fail closed)."""
    if explicit is not None:
        if (
            isinstance(explicit, bool)
            or not isinstance(explicit, int)
            or explicit <= 0
            or explicit > _MAX_CONFIGURABLE_BYTE_LIMIT
        ):
            raise MongrelKVValidationError(
                f"{param_name} must be a positive integer <= {_MAX_CONFIGURABLE_BYTE_LIMIT}, "
                f"got {explicit!r}"
            )
        return int(explicit)

    resolved_env: tuple[str, int] | None = None
    for name in env_names:
        raw = os.environ.get(name)
        if raw is None:
            continue
        if not _POSITIVE_INT_RE.fullmatch(raw):
            raise MongrelKVValidationError(
                f"Invalid {name}={raw!r}: expected a positive integer byte count"
            )
        if len(raw) > 64 or len(raw.lstrip("0")) > 20:
            raise MongrelKVValidationError(
                f"Invalid {name}={raw[:32]!r}...: must be in 1..={_MAX_CONFIGURABLE_BYTE_LIMIT}"
            )
        try:
            val = int(raw)
        except ValueError as exc:
            raise MongrelKVValidationError(
                f"Invalid {name}={raw[:32]!r}: expected a positive integer byte count"
            ) from exc
        if val <= 0 or val > _MAX_CONFIGURABLE_BYTE_LIMIT:
            raise MongrelKVValidationError(
                f"Invalid {name}={raw!r}: must be in 1..={_MAX_CONFIGURABLE_BYTE_LIMIT}"
            )
        if resolved_env is not None and resolved_env[1] != val:
            raise MongrelKVValidationError(
                f"Conflicting byte limit env vars {resolved_env[0]}={resolved_env[1]} "
                f"and {name}={val}"
            )
        resolved_env = (name, val)

    if resolved_env is not None:
        return resolved_env[1]

    if (
        isinstance(default, bool)
        or not isinstance(default, int)
        or default <= 0
        or default > _MAX_CONFIGURABLE_BYTE_LIMIT
    ):
        raise MongrelKVValidationError(
            f"{param_name} default must be a positive integer <= {_MAX_CONFIGURABLE_BYTE_LIMIT}, "
            f"got {default!r}"
        )
    return int(default)


def resolve_max_blob_bytes(max_blob_bytes: int | None = None) -> int:
    """Resolve effective MKKV blob byte cap (kwarg > MONGRELKV_MAX_BLOB_BYTES > default)."""
    return _resolve_positive_byte_limit(
        max_blob_bytes,
        ("MONGRELKV_MAX_BLOB_BYTES", "MLX_MONGRELKV_MAX_BLOB_BYTES"),
        int(MAX_MONGREL_KV_BLOB_BYTES),
        param_name="max_blob_bytes",
    )


def resolve_max_decoded_bytes(max_decoded_bytes: int | None = None) -> int:
    """Resolve effective MKKV decoded FP32 byte cap (kwarg > MONGRELKV_MAX_DECODED_BYTES > default)."""
    return _resolve_positive_byte_limit(
        max_decoded_bytes,
        ("MONGRELKV_MAX_DECODED_BYTES", "MLX_MONGRELKV_MAX_DECODED_BYTES"),
        int(MAX_DECODED_BYTES),
        param_name="max_decoded_bytes",
    )


def _blob_limit_override_hint(required_bytes: int | None = None) -> str:
    if required_bytes is not None:
        if required_bytes > _MAX_CONFIGURABLE_BYTE_LIMIT:
            return f"exceeds hard maximum {_MAX_CONFIGURABLE_BYTE_LIMIT} bytes"
        return (
            f"set MONGRELKV_MAX_BLOB_BYTES to at least {required_bytes} "
            f"or pass max_blob_bytes={required_bytes} to override"
        )
    return _BLOB_LIMIT_OVERRIDE_HINT


def _decoded_limit_override_hint(required_bytes: int | None = None) -> str:
    if required_bytes is not None:
        if required_bytes > _MAX_CONFIGURABLE_BYTE_LIMIT:
            return f"exceeds hard maximum {_MAX_CONFIGURABLE_BYTE_LIMIT} bytes"
        return (
            f"set MONGRELKV_MAX_DECODED_BYTES to at least {required_bytes} "
            f"or pass max_decoded_bytes={required_bytes} to override"
        )
    return _DECODED_LIMIT_OVERRIDE_HINT


def _format_ceiling_error(
    msg: str,
    override_hint: str | Callable[[int | None], str] | None,
    *,
    required_bytes: int | None = None,
) -> str:
    if override_hint:
        hint = (
            override_hint(required_bytes)
            if callable(override_hint)
            else override_hint
        )
        if hint:
            return f"{msg} ({hint})"
    return msg


def _mkkv_page_decoded_fp32_bytes(page: Any) -> int:
    """Exact worst-case expanded FP32 byte size of an MKKV page (1 plane for MLA, 2 for K+V)."""
    planes = 1 if getattr(page, "is_mla", False) else 2
    return sum(
        int(page.n_tokens) * int(page.n_kv_heads) * int(lv.head_dim) * planes * 4
        for lv in page.layers
    )


def load_hmac_key_file(path: str | Path) -> bytes:
    """Load an HMAC key from a regular owner-only (0600) file <= 4096 bytes (fail closed)."""
    p = Path(path)
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(str(p), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Refusing symlinked HMAC key file: {p}") from exc
        if exc.errno in (errno.ENXIO, errno.EISDIR):
            raise ValueError(f"HMAC key file is not a regular file: {p}") from exc
        raise ValueError(f"Cannot open HMAC key file {p}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"HMAC key file is not a regular file: {p}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise ValueError(f"HMAC key file must be owned by the current user: {p}")
        if (st.st_mode & 0o077) != 0:
            raise ValueError(
                f"HMAC key file must have owner-only permissions (0600): {p}"
            )
        if st.st_size > MAX_HMAC_KEY_BYTES:
            raise ValueError(
                f"HMAC key file size {st.st_size} exceeds {MAX_HMAC_KEY_BYTES}-byte limit"
            )
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read(MAX_HMAC_KEY_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > MAX_HMAC_KEY_BYTES:
        raise ValueError(
            f"HMAC key file exceeded {MAX_HMAC_KEY_BYTES}-byte limit during read"
        )
    key = data.strip(b" \t\r\n")
    if not key:
        raise ValueError(f"HMAC key file is empty: {p}")
    return key


def resolve_mongrel_kv_hmac_key(
    *, key_str: str | None = None, key_file: str | Path | None = None
) -> bytes | None:
    """Resolve optional CLI HMAC key from `--mongrel-kv-hmac-key-file` (preferred) or `--mongrel-kv-hmac-key`."""
    has_str = isinstance(key_str, str) and bool(key_str)
    has_file = key_file is not None and bool(str(key_file).strip())
    if has_str and has_file:
        raise ValueError(
            "Specify at most one of --mongrel-kv-hmac-key-file or --mongrel-kv-hmac-key"
        )
    if has_file:
        assert key_file is not None
        return load_hmac_key_file(key_file)
    if has_str:
        assert key_str is not None
        return key_str.encode("utf-8")
    return None


@dataclass(frozen=True)
class MongrelKVCapabilities:
    """Dynamic MongrelKV + Hybrid capability descriptor for a loaded MLX model."""

    arch_family: str
    model_type: str
    supports_mkkv: bool
    supports_mhsp: bool
    supports_chsp: bool
    supports_inject: bool
    supports_extract: bool
    is_looped: bool
    concrete_layers: int
    global_layers: tuple[int, ...] = ()
    swa_layers: tuple[int, ...] = ()
    gdn_layers: tuple[int, ...] = ()
    mamba2_layers: tuple[int, ...] = ()
    mla_layers: tuple[int, ...] = ()
    ple_layer_index: int | None = None
    supported_mkkv_scopes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch_family": self.arch_family,
            "model_type": self.model_type,
            "supports_mkkv": self.supports_mkkv,
            "supports_mhsp": self.supports_mhsp,
            "supports_chsp": self.supports_chsp,
            "supports_inject": self.supports_inject,
            "supports_extract": self.supports_extract,
            "is_looped": self.is_looped,
            "concrete_layers": self.concrete_layers,
            "global_layers": list(self.global_layers),
            "swa_layers": list(self.swa_layers),
            "gdn_layers": list(self.gdn_layers),
            "mamba2_layers": list(self.mamba2_layers),
            "mla_layers": list(self.mla_layers),
            "ple_layer_index": self.ple_layer_index,
            "supported_mkkv_scopes": list(self.supported_mkkv_scopes),
        }


@dataclass(frozen=True)
class PreparedMongrelKVInjection:
    """Verified, immutable MongrelKV injection payload attached to a Rapid-MLX Request."""

    loaded: Any
    pos_offset: int
    captured_token_origin: int
    cache_salt: str
    page_ref: str
    tenant_id: str | None = None
    is_pure_gqa: bool = False
    raw_blob: bytes | None = None
    raw_blob_loader: Callable[[], bytes] | None = None
    policy_digest: str = ""
    model_key: Any = None
    page_cache: Any = None
    max_blob_bytes: int | None = None
    max_decoded_bytes: int | None = None

    @property
    def page(self) -> Any:
        return self.loaded.page

    @property
    def page_sha256(self) -> str:
        return str(self.loaded.sha256)

    @property
    def injected_tokens(self) -> int:
        return prepared_mongrel_kv_injected_tokens(self)


_DEFAULT_PAGE_CACHE_LOCK = threading.Lock()
_DEFAULT_PAGE_CACHE: Any = None


def _callable_accepts_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if kwarg in sig.parameters:
        return True
    return any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def get_default_mongrelkv_page_cache() -> Any:
    """Return the process-wide default bounded MongrelKVPageCache (immutable_page_cache=False)."""
    global _DEFAULT_PAGE_CACHE
    if MongrelKVPageCache is None:
        return None
    with _DEFAULT_PAGE_CACHE_LOCK:
        if _DEFAULT_PAGE_CACHE is None:
            _DEFAULT_PAGE_CACHE = MongrelKVPageCache(immutable_page_cache=False)
        return _DEFAULT_PAGE_CACHE


def _parse_bool_env(names: Sequence[str], default: bool = False) -> bool:
    for name in names:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            continue
        low = raw.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    return default


def _page_decoded_fp32_bytes(page: Any) -> int:
    """Exact worst-case materialized FP32/i32 byte size for MKKV, MHSP, or CHSP pages."""
    if isinstance(page, MongrelKVPage):
        return _mkkv_page_decoded_fp32_bytes(page)
    if isinstance(page, Qwen4StatePage):
        hdr = page.header
        n_pos = int(page.envelope.n_pos)
        total = (hdr.ple_conv_elements() + hdr.nextn_elements()) * 4 + n_pos * 4
        for layer in page.layers:
            row = layer.row
            if row.presence & MHSP_PRESENCE_KV:
                total += 2 * hdr.kv_f32_bytes(n_pos)
            if (row.presence & MHSP_PRESENCE_INDEXER) and hdr.idx_hd > 0:
                total += (MHSP_INDEXER_RING_ENTRIES + int(row.n_pool)) * hdr.idx_hd * 4
            if row.presence & MHSP_PRESENCE_CONV:
                total += hdr.gdn_conv_elements() * 4
            if row.presence & MHSP_PRESENCE_GDN:
                total += hdr.gdn_state_elements() * 4
        return total
    if isinstance(page, CascadeStatePage):
        hdr = page.header
        n_pos = int(page.envelope.n_pos)
        total = (
            hdr.n_attn * 2 * hdr.attn_f32_tensor_bytes(n_pos)
            + hdr.n_mamba * (hdr.conv_elements() + hdr.ssm_elements()) * 4
        )
        if hdr.last_hidden_valid:
            total += hdr.hidden * 4
        return total
    return 0


def _precheck_encode_mkkv_caps(
    *,
    version: int,
    scope: str,
    n_tokens: int,
    n_kv_heads: int,
    layers_kv: Mapping[int, tuple[np.ndarray, np.ndarray | None]],
    layer_quants: Mapping[int, Any],
    eff_max_blob: int,
    eff_max_decoded: int,
) -> None:
    """Enforce exact decoded and wire byte ceilings before calling any MKKV encoder."""
    is_mla = scope == GENERIC_MLA_SCOPE
    planes = 1 if is_mla else 2
    desc_bytes = 22 if version == 1 else 24
    total_decoded = 0
    total_wire = 20
    for lid, (k_arr, _) in layers_kv.items():
        hd = int(np.asarray(k_arr).shape[-1])
        total_decoded += n_tokens * n_kv_heads * hd * planes * 4
        lq = layer_quants[lid]
        if callable(expected_mkkv_layer_kv_lengths):
            kd, vd, ks, vs = expected_mkkv_layer_kv_lengths(
                scope, lq, n_tokens, n_kv_heads, hd
            )
            total_wire += desc_bytes + kd + vd + ks + vs
    if total_decoded > eff_max_decoded:
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"MKKV decoded FP32 size {total_decoded} exceeds {eff_max_decoded} bytes",
                _decoded_limit_override_hint(total_decoded),
            )
        )
    if callable(expected_mkkv_layer_kv_lengths) and total_wire > eff_max_blob:
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"MKKV wire blob size {total_wire} exceeds {eff_max_blob} bytes",
                _blob_limit_override_hint(total_wire),
            )
        )


def configure_default_mongrelkv_page_cache(
    *,
    immutable_page_cache: bool = False,
    strict_disk_reverify: bool | None = None,
    path_meta_cache_max_entries: int = DEFAULT_PATH_META_CACHE_MAX_ENTRIES,
    path_meta_cache_max_bytes: int = DEFAULT_PATH_META_CACHE_MAX_BYTES,
    hydrated_cache_max_entries: int = DEFAULT_HYDRATED_CACHE_MAX_ENTRIES,
    hydrated_cache_max_bytes: int = DEFAULT_HYDRATED_CACHE_MAX_BYTES,
) -> Any:
    """Configure and replace the process-wide default MongrelKVPageCache."""
    global _DEFAULT_PAGE_CACHE
    if MongrelKVPageCache is None:
        return None
    eff_strict = (
        strict_disk_reverify
        if strict_disk_reverify is not None
        else _parse_bool_env(
            ("MONGRELKV_STRICT_DISK_REVERIFY", "MLX_MONGRELKV_STRICT_DISK_REVERIFY"),
            False,
        )
    )
    kwargs: dict[str, Any] = {
        "immutable_page_cache": immutable_page_cache,
        "hydrated_cache_max_entries": hydrated_cache_max_entries,
        "hydrated_cache_max_bytes": hydrated_cache_max_bytes,
    }
    if _callable_accepts_kwarg(MongrelKVPageCache.__init__, "strict_disk_reverify"):
        kwargs["strict_disk_reverify"] = strict_disk_reverify
    elif eff_strict is True:
        raise MongrelKVCompatibilityError(
            "strict_disk_reverify=True is not supported by the installed MongrelKVPageCache; "
            "upgrade mongrelkv-mlx"
        )
    if _callable_accepts_kwarg(
        MongrelKVPageCache.__init__, "path_meta_cache_max_entries"
    ):
        kwargs["path_meta_cache_max_entries"] = path_meta_cache_max_entries
    if _callable_accepts_kwarg(
        MongrelKVPageCache.__init__, "path_meta_cache_max_bytes"
    ):
        kwargs["path_meta_cache_max_bytes"] = path_meta_cache_max_bytes
    cache = MongrelKVPageCache(**kwargs)
    with _DEFAULT_PAGE_CACHE_LOCK:
        _DEFAULT_PAGE_CACHE = cache
    return cache


def get_mongrelkv_cache_stats(page_cache: Any = None) -> dict[str, dict[str, int]]:
    """Return bounded LRU and stat fast-path telemetry for the active MongrelKVPageCache."""
    cache = page_cache if page_cache is not None else get_default_mongrelkv_page_cache()
    if cache is None:
        return {}
    getter = getattr(cache, "get_cache_stats", None)
    if callable(getter):
        return getter()
    return {}


def is_complete_pure_gqa_mongrelkv(model: Any, page: Any) -> bool:
    """Return True iff `page` is a complete pure-GQA MKKV page covering every concrete layer."""
    if not HAS_MONGRELKV or not isinstance(page, MongrelKVPage):
        return False
    if page.has_local_layers or getattr(page, "is_mla", False):
        return False
    caps = describe_rapid_mongrelkv_capabilities(model)
    if (
        not caps.supports_mkkv
        or caps.is_looped
        or caps.swa_layers
        or caps.gdn_layers
        or caps.mamba2_layers
        or caps.mla_layers
        or caps.concrete_layers <= 0
        or len(caps.global_layers) != caps.concrete_layers
    ):
        return False
    page_lids = tuple(sorted(layer.layer_id for layer in page.layers))
    return page_lids == caps.global_layers


def prepared_mongrel_kv_injected_tokens(prepared: Any) -> int:
    """Return the number of KV prefix tokens contributed by a prepared MongrelKV page."""
    if prepared is None:
        return 0
    page = getattr(prepared, "page", None)
    if page is None:
        return 0
    n_tokens = getattr(page, "n_tokens", None)
    if isinstance(n_tokens, int) and n_tokens > 0:
        return n_tokens
    env = getattr(page, "envelope", None)
    n_pos = getattr(env, "n_pos", None)
    if isinstance(n_pos, int) and n_pos > 0:
        return n_pos
    return 0


def escape_untrusted_cache_salt(cache_salt: str | None) -> str | None:
    """Escape caller-supplied cache salts starting with the MongrelKV namespace prefix."""
    if cache_salt is None:
        return None
    if cache_salt.startswith(MONGRELKV_SALT_PREFIX):
        return f"{STANDARD_SALT_PREFIX}{cache_salt}"
    return cache_salt


def has_mongrel_kv_fields(request: Any) -> bool:
    """Fast O(1) check so standard non-MongrelKV requests incur zero overhead."""
    return (
        getattr(request, "mongrel_kv", None) is not None
        or getattr(request, "mongrel_kv_page", None) is not None
        or getattr(request, "mongrel_kv_pos_offset", None) is not None
    )


def normalize_mongrel_kv_request(
    mongrel_kv: MongrelKVRequestOptions | Mapping[str, Any] | None,
    mongrel_kv_page: str | None = None,
    mongrel_kv_pos_offset: int | None = None,
) -> MongrelKVRequestOptions | None:
    """Normalize structured and flat request fields, rejecting contradictions fail-closed."""
    if mongrel_kv is None and mongrel_kv_page is None and mongrel_kv_pos_offset is None:
        return None

    if mongrel_kv is not None:
        opts = (
            mongrel_kv
            if isinstance(mongrel_kv, MongrelKVRequestOptions)
            else MongrelKVRequestOptions.model_validate(mongrel_kv)
        )
        if mongrel_kv_page is not None and mongrel_kv_page != opts.page:
            raise HTTPException(
                status_code=400,
                detail="mongrel_kv_page conflicts with mongrel_kv.page",
            )
        if (
            mongrel_kv_pos_offset is not None
            and mongrel_kv_pos_offset != opts.pos_offset
        ):
            raise HTTPException(
                status_code=400,
                detail="mongrel_kv_pos_offset conflicts with mongrel_kv.pos_offset",
            )
        return opts

    if mongrel_kv_page is None:
        raise HTTPException(
            status_code=400,
            detail="mongrel_kv_pos_offset requires mongrel_kv or mongrel_kv_page",
        )
    return MongrelKVRequestOptions(
        page=mongrel_kv_page,
        pos_offset=0 if mongrel_kv_pos_offset is None else mongrel_kv_pos_offset,
    )


def enforce_mongrel_kv_thinking_disabled(
    request: Any,
    *,
    enable_thinking: bool | None = None,
    chat_template_kwargs: Any = None,
    thinking_type: str | None = None,
    reasoning_effort: str | None = None,
    reasoning_max_tokens: int | None = None,
) -> None:
    """Fail closed with HTTP 400 on ANY client thinking/reasoning/effort/budget control."""

    def _get(obj: Any, key: str) -> Any:
        if obj is None:
            return None
        if isinstance(obj, Mapping):
            return obj.get(key)
        val = getattr(obj, key, None)
        if val is None:
            extra = getattr(obj, "model_extra", None)
            if isinstance(extra, Mapping):
                val = extra.get(key)
        return val

    for et_val in (_get(request, "enable_thinking"), enable_thinking):
        if et_val is not None and et_val is not False:
            raise HTTPException(
                status_code=400,
                detail="MongrelKV pages require enable_thinking=false",
            )
    if _get(request, "preserve_thinking") not in (None, False):
        raise HTTPException(
            status_code=400,
            detail="MongrelKV pages require preserve_thinking=false",
        )
    tm_val = _get(request, "thinking_mode")
    if tm_val is not None and tm_val is not False:
        if (
            not isinstance(tm_val, str)
            or tm_val.strip().lower() not in _DISABLED_THINKING_MODES
        ):
            raise HTTPException(
                status_code=400,
                detail=f"MongrelKV pages require thinking_mode disabled (got {tm_val!r})",
            )

    for ctk_src in (
        _get(request, "chat_template_kwargs"),
        chat_template_kwargs,
    ):
        if ctk_src is None:
            continue
        if not isinstance(ctk_src, Mapping):
            raise HTTPException(
                status_code=400,
                detail="chat_template_kwargs must be a JSON object when using MongrelKV",
            )
        if "enable_thinking" in ctk_src:
            ct_val = ctk_src.get("enable_thinking")
            if ct_val is not None and ct_val is not False:
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages require enable_thinking=false",
                )
        if ctk_src.get("preserve_thinking") not in (None, False):
            raise HTTPException(
                status_code=400,
                detail="MongrelKV pages require chat_template_kwargs.preserve_thinking=false",
            )
        ct_tm = ctk_src.get("thinking_mode")
        if ct_tm is not None and ct_tm is not False:
            if (
                not isinstance(ct_tm, str)
                or ct_tm.strip().lower() not in _DISABLED_THINKING_MODES
            ):
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages require chat_template_kwargs.thinking_mode disabled",
                )
        for eff_key in ("reasoning_effort", "effort", "effort_name"):
            if eff_key in ctk_src and ctk_src.get(eff_key) is not None:
                ct_eff = ctk_src.get(eff_key)
                if not isinstance(ct_eff, str) or ct_eff.strip().lower() not in _DISABLED_EFFORTS:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "MongrelKV pages require reasoning/thinking disabled "
                            f"(got chat_template_kwargs.{eff_key}={ct_eff!r})"
                        ),
                    )
        for bkey in _BUDGET_KEYS:
            if ctk_src.get(bkey) is not None:
                raise HTTPException(
                    status_code=400,
                    detail=f"MongrelKV pages cannot be combined with chat_template_kwargs.{bkey}",
                )
        ct_thinking = ctk_src.get("thinking")
        if ct_thinking is not None and ct_thinking is not False:
            if isinstance(ct_thinking, Mapping):
                tt = ct_thinking.get("type")
                if not isinstance(tt, str) or tt.strip().lower() != "disabled":
                    raise HTTPException(
                        status_code=400,
                        detail="MongrelKV pages require chat_template_kwargs.thinking disabled",
                    )
                if ct_thinking.get("budget_tokens") is not None:
                    raise HTTPException(
                        status_code=400,
                        detail="MongrelKV pages cannot be combined with chat_template_kwargs.thinking.budget_tokens",
                    )
            else:
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages require chat_template_kwargs.thinking disabled",
                )
        ct_reasoning = ctk_src.get("reasoning")
        if ct_reasoning is not None and ct_reasoning is not False:
            if isinstance(ct_reasoning, Mapping):
                if (
                    not ct_reasoning
                    or ct_reasoning.get("enabled") not in (None, False)
                    or ct_reasoning.get("max_tokens") is not None
                    or ct_reasoning.get("budget_tokens") is not None
                    or (
                        ct_reasoning.get("effort") is not None
                        and (
                            not isinstance(ct_reasoning.get("effort"), str)
                            or ct_reasoning.get("effort").strip().lower()
                            not in _DISABLED_EFFORTS
                        )
                    )
                ):
                    raise HTTPException(
                        status_code=400,
                        detail="MongrelKV pages require chat_template_kwargs.reasoning disabled",
                    )
            else:
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages require chat_template_kwargs.reasoning disabled",
                )
        ct_oc = ctk_src.get("output_config")
        if isinstance(ct_oc, Mapping):
            oc_eff = ct_oc.get("effort")
            if oc_eff is not None and (
                not isinstance(oc_eff, str)
                or oc_eff.strip().lower() not in _DISABLED_EFFORTS
            ):
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages require chat_template_kwargs.output_config.effort disabled",
                )
            if ct_oc.get("budget_tokens") is not None:
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages cannot be combined with chat_template_kwargs.output_config.budget_tokens",
                )
            oc_th = ct_oc.get("thinking")
            if oc_th is not None and oc_th is not False:
                if (
                    not isinstance(oc_th, Mapping)
                    or str(oc_th.get("type", "")).strip().lower() != "disabled"
                    or oc_th.get("budget_tokens") is not None
                ):
                    raise HTTPException(
                        status_code=400,
                        detail="MongrelKV pages require chat_template_kwargs.output_config.thinking disabled",
                    )

    for eff_val in (
        _get(request, "reasoning_effort"),
        _get(request, "effort"),
        _get(request, "effort_name"),
        reasoning_effort,
    ):
        if eff_val is not None:
            if not isinstance(eff_val, str) or eff_val.strip().lower() not in _DISABLED_EFFORTS:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "MongrelKV pages require reasoning/thinking disabled "
                        f"(got reasoning_effort/effort={eff_val!r})"
                    ),
                )

    for bkey in _BUDGET_KEYS:
        if _get(request, bkey) is not None:
            raise HTTPException(
                status_code=400,
                detail=f"MongrelKV pages cannot be combined with {bkey}",
            )
    if reasoning_max_tokens is not None:
        raise HTTPException(
            status_code=400,
            detail="MongrelKV pages cannot be combined with reasoning_max_tokens",
        )

    req_thinking_obj = _get(request, "thinking")
    if req_thinking_obj is not None and req_thinking_obj is not False:
        if isinstance(req_thinking_obj, Mapping):
            tt = req_thinking_obj.get("type")
            if not isinstance(tt, str) or tt.strip().lower() != "disabled":
                raise HTTPException(
                    status_code=400,
                    detail=f"MongrelKV pages require thinking disabled (got thinking={req_thinking_obj!r})",
                )
            if req_thinking_obj.get("budget_tokens") is not None:
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages cannot be combined with thinking.budget_tokens",
                )
        else:
            tt = getattr(req_thinking_obj, "type", None)
            if not isinstance(tt, str) or tt.strip().lower() != "disabled":
                raise HTTPException(
                    status_code=400,
                    detail=f"MongrelKV pages require thinking disabled (got thinking.type={tt!r})",
                )
            if getattr(req_thinking_obj, "budget_tokens", None) is not None:
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages cannot be combined with thinking.budget_tokens",
                )
    if thinking_type is not None and str(thinking_type).strip().lower() != "disabled":
        raise HTTPException(
            status_code=400,
            detail=f"MongrelKV pages require thinking disabled (got thinking.type={thinking_type!r})",
        )

    req_reasoning = _get(request, "reasoning")
    if req_reasoning is not None and req_reasoning is not False:
        if isinstance(req_reasoning, Mapping):
            if not req_reasoning:
                raise HTTPException(
                    status_code=400,
                    detail="Empty reasoning object is forbidden with MongrelKV pages",
                )
            if req_reasoning.get("enabled") not in (None, False):
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages require reasoning.enabled=false",
                )
            r_eff = req_reasoning.get("effort")
            if r_eff is not None and (
                not isinstance(r_eff, str)
                or r_eff.strip().lower() not in _DISABLED_EFFORTS
            ):
                raise HTTPException(
                    status_code=400,
                    detail=f"MongrelKV pages require reasoning disabled (got reasoning.effort={r_eff!r})",
                )
            if (
                req_reasoning.get("max_tokens") is not None
                or req_reasoning.get("budget_tokens") is not None
            ):
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages cannot be combined with reasoning token budgets",
                )
        else:
            raise HTTPException(
                status_code=400,
                detail="MongrelKV pages require reasoning disabled",
            )

    output_cfg = _get(request, "output_config")
    if output_cfg is not None:
        oc_eff = (
            output_cfg.get("effort")
            if isinstance(output_cfg, Mapping)
            else getattr(output_cfg, "effort", None)
        )
        if oc_eff is not None and (
            not isinstance(oc_eff, str)
            or oc_eff.strip().lower() not in _DISABLED_EFFORTS
        ):
            raise HTTPException(
                status_code=400,
                detail=f"MongrelKV pages require output_config.effort disabled (got {oc_eff!r})",
            )
        oc_budget = (
            output_cfg.get("budget_tokens")
            if isinstance(output_cfg, Mapping)
            else getattr(output_cfg, "budget_tokens", None)
        )
        if oc_budget is not None:
            raise HTTPException(
                status_code=400,
                detail="MongrelKV pages cannot be combined with output_config.budget_tokens",
            )
        oc_th = (
            output_cfg.get("thinking")
            if isinstance(output_cfg, Mapping)
            else getattr(output_cfg, "thinking", None)
        )
        if oc_th is not None and oc_th is not False:
            oc_th_type = (
                oc_th.get("type")
                if isinstance(oc_th, Mapping)
                else getattr(oc_th, "type", None)
            )
            oc_th_budget = (
                oc_th.get("budget_tokens")
                if isinstance(oc_th, Mapping)
                else getattr(oc_th, "budget_tokens", None)
            )
            if (
                not isinstance(oc_th_type, str)
                or oc_th_type.strip().lower() != "disabled"
                or oc_th_budget is not None
            ):
                raise HTTPException(
                    status_code=400,
                    detail="MongrelKV pages require output_config.thinking disabled",
                )


def extract_anthropic_system_prompt(system: Any) -> str | None:
    """Extract canonical plain-text system prompt from Anthropic Messages ``system``.

    Fails closed on any non-text or malformed block so non-text payloads cannot
    smuggle past ``system_prompt_sha256`` verification.
    """
    if system is None:
        return None
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts: list[str] = []
        for item in system:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if item.get("type") != "text" or not isinstance(item.get("text"), str):
                    raise HTTPException(
                        status_code=400,
                        detail="Unsupported non-text Anthropic system block for MongrelKV verification",
                    )
                parts.append(item["text"])
            else:
                if getattr(item, "type", None) != "text" or not isinstance(
                    getattr(item, "text", None), str
                ):
                    raise HTTPException(
                        status_code=400,
                        detail="Malformed or non-text Anthropic system block for MongrelKV verification",
                    )
                parts.append(item.text)
        return "\n".join(parts)
    raise HTTPException(
        status_code=400,
        detail="Unsupported Anthropic system prompt shape for MongrelKV verification",
    )


_MEDIA_BLOCK_TYPES = frozenset(
    {
        "image",
        "image_url",
        "input_image",
        "video",
        "video_url",
        "input_video",
        "audio",
        "audio_url",
        "input_audio",
        "document",
        "file",
    }
)


def _content_contains_media(content: Any) -> bool:
    if content is None or isinstance(content, str):
        return False
    if isinstance(content, Mapping):
        block_type = content.get("type")
        if isinstance(block_type, str) and block_type.lower() in _MEDIA_BLOCK_TYPES:
            return True
        for key in ("image_url", "video_url", "input_audio", "image", "video", "audio"):
            if content.get(key) is not None:
                return True
        nested = content.get("content")
        return _content_contains_media(nested) if nested is not None else False
    if isinstance(content, (list, tuple)):
        return any(_content_contains_media(item) for item in content)
    block_type = getattr(content, "type", None)
    if isinstance(block_type, str) and block_type.lower() in _MEDIA_BLOCK_TYPES:
        return True
    for attr in ("image_url", "video_url", "input_audio", "image", "video", "audio"):
        if getattr(content, attr, None) is not None:
            return True
    nested = getattr(content, "content", None)
    return _content_contains_media(nested) if nested is not None else False


def messages_contain_multimodal_media(messages: Sequence[Any] | None) -> bool:
    """Return True if any OpenAI or Anthropic message carries multimodal media."""
    if not messages:
        return False
    for msg in messages:
        if isinstance(msg, Mapping):
            for key in ("images", "videos", "audios"):
                if msg.get(key):
                    return True
            if _content_contains_media(msg.get("content")):
                return True
        else:
            for attr in ("images", "videos", "audios"):
                if getattr(msg, attr, None):
                    return True
            if _content_contains_media(getattr(msg, "content", None)):
                return True
    return False


def validate_chat_system_messages(messages: Sequence[Any] | None) -> None:
    """Fail closed if any OpenAI system/developer message contains non-text parts."""
    if not messages:
        return
    for msg in messages:
        role = (
            msg.get("role") if isinstance(msg, Mapping) else getattr(msg, "role", None)
        )
        if role not in ("system", "developer"):
            continue
        content = (
            msg.get("content")
            if isinstance(msg, Mapping)
            else getattr(msg, "content", None)
        )
        if content is None or isinstance(content, str):
            continue
        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    continue
                if isinstance(part, Mapping):
                    if part.get("type") not in ("text", "input_text") or not isinstance(
                        part.get("text"), str
                    ):
                        raise HTTPException(
                            status_code=400,
                            detail="Unsupported non-text system message content block for MongrelKV verification",
                        )
                else:
                    if getattr(part, "type", None) not in (
                        "text",
                        "input_text",
                    ) or not isinstance(getattr(part, "text", None), str):
                        raise HTTPException(
                            status_code=400,
                            detail="Unsupported non-text system message content block for MongrelKV verification",
                        )
        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported system message content shape for MongrelKV verification",
            )


def extract_effective_chat_system_prompt(messages: Sequence[Any] | None) -> str:
    """Extract canonical chat system+developer prompt text (fail closed on non-text blocks)."""
    if not messages:
        return ""
    parts: list[str] = []
    for msg in messages:
        role = (
            msg.get("role") if isinstance(msg, Mapping) else getattr(msg, "role", None)
        )
        if role not in ("system", "developer"):
            continue
        content = (
            msg.get("content")
            if isinstance(msg, Mapping)
            else getattr(msg, "content", None)
        )
        if content is None:
            parts.append("")
        elif isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            frags: list[str] = []
            for part in content:
                if isinstance(part, str):
                    frags.append(part)
                elif isinstance(part, Mapping):
                    if part.get("type") not in ("text", "input_text") or not isinstance(
                        part.get("text"), str
                    ):
                        raise HTTPException(
                            status_code=400,
                            detail="Unsupported non-text system message content block for MongrelKV verification",
                        )
                    frags.append(part["text"])
                else:
                    if getattr(part, "type", None) not in (
                        "text",
                        "input_text",
                    ) or not isinstance(getattr(part, "text", None), str):
                        raise HTTPException(
                            status_code=400,
                            detail="Unsupported non-text system message content block for MongrelKV verification",
                        )
                    frags.append(part.text)
            parts.append("".join(frags))
        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported system message content shape for MongrelKV verification",
            )
    return "\n".join(parts)


def reject_unsupported_mongrel_kv_fields(
    payload: Any, *, endpoint: str = "/v1/responses"
) -> None:
    """Fail closed when MongrelKV fields are passed to an unsupported endpoint."""
    extra = getattr(payload, "model_extra", None)
    for key in (
        "mongrel_kv",
        "mongrel_kv_page",
        "mongrel_kv_pages",
        "mongrel_kv_pos_offset",
    ):
        val = (
            payload.get(key)
            if isinstance(payload, Mapping)
            else getattr(payload, key, None)
        )
        if val is None and isinstance(extra, Mapping):
            val = extra.get(key)
        if val is not None:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"MongrelKV injection is not supported on {endpoint}; "
                    "use /v1/chat/completions, /v1/completions, or /v1/messages"
                ),
            )


def _extract_captured_token_origin(loaded: Any) -> int:
    manifest = getattr(loaded, "manifest", None)
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("captured_token_origin") is None
    ):
        return 0
    origin = manifest["captured_token_origin"]
    if isinstance(origin, bool) or not isinstance(origin, int) or origin < 0:
        raise MongrelKVCompatibilityError(
            f"manifest.captured_token_origin must be a non-negative integer, got {origin!r}"
        )
    return origin


def _iter_dtype_candidate_modules(model: Any) -> list[Any]:
    """Return candidate submodules supporting mlx-lm LLMs, VLMs, SharedTextModel, and adapters."""
    candidates: list[Any] = []
    seen: set[int] = set()

    def _add(obj: Any) -> None:
        if obj is not None and id(obj) not in seen:
            seen.add(id(obj))
            candidates.append(obj)

    for root in (
        getattr(model, "_language_model", None),
        getattr(model, "language_model", None),
        getattr(model, "_model", None),
        model,
        getattr(model, "_vlm_model", None),
    ):
        if root is None:
            continue
        for attr in ("model", "backbone"):
            sub = getattr(root, attr, None)
            if sub is not None:
                _add(sub)
                lm = getattr(sub, "language_model", None)
                _add(lm)
                _add(getattr(lm, "model", None))
        _add(root)
    return candidates


def _resolve_model_layers(model: Any) -> Sequence[Any] | None:
    if model is None:
        return None
    layers = getattr(model, "layers", None)
    if layers is not None:
        return layers
    for obj in _iter_dtype_candidate_modules(model):
        sub_layers = getattr(obj, "layers", None)
        if sub_layers is not None:
            return sub_layers
    return None


def _infer_model_dtype_name_pure(model: Any) -> str:
    """Read weight dtype metadata without triggering any MLX array op or Metal eval."""
    if model is None:
        return "float32"
    for obj in _iter_dtype_candidate_modules(model):
        for attr_name in ("embed_tokens", "embeddings", "norm", "norm_f"):
            mod = getattr(obj, attr_name, None)
            if mod is None:
                continue
            # QuantizedEmbedding packs weights as uint32; scales carries compute dtype.
            for param_name in ("scales", "weight"):
                w = getattr(mod, param_name, None)
                dt = getattr(w, "dtype", None)
                if dt is not None:
                    s = str(dt)
                    if "float16" in s and "bfloat16" not in s:
                        return "float16"
                    if "bfloat16" in s:
                        return "bfloat16"
                    if "float32" in s:
                        return "float32"
    layers = _resolve_model_layers(model)
    if layers:
        for norm_attr in ("input_layernorm", "post_attention_layernorm"):
            w = getattr(getattr(layers[0], norm_attr, None), "weight", None)
            dt = getattr(w, "dtype", None)
            if dt is not None:
                s = str(dt)
                if "float16" in s and "bfloat16" not in s:
                    return "float16"
                if "bfloat16" in s:
                    return "bfloat16"
                if "float32" in s:
                    return "float32"
    return "float32"


def _infer_model_dtype(model: Any) -> Any:
    """Infer MLX floating dtype across raw LLMs, VLMs, SharedTextModel, and QuantizedEmbedding."""
    if not HAS_MLX or mx is None:
        return np.float32
    if model is None:
        return mx.float32
    float_dtypes = (mx.float32, mx.float16, mx.bfloat16)
    for obj in _iter_dtype_candidate_modules(model):
        for emb_name in ("embed_tokens", "embeddings"):
            emb = getattr(obj, emb_name, None)
            if emb is None:
                continue
            for param_name in ("scales", "weight"):
                w = getattr(emb, param_name, None)
                if isinstance(w, mx.array) and w.dtype in float_dtypes:
                    return w.dtype
        norm = getattr(obj, "norm", None) or getattr(obj, "norm_f", None)
        w = getattr(norm, "weight", None)
        if isinstance(w, mx.array) and w.dtype in float_dtypes:
            return w.dtype
    layers = _resolve_model_layers(model)
    if layers:
        for norm_attr in ("input_layernorm", "post_attention_layernorm"):
            w = getattr(getattr(layers[0], norm_attr, None), "weight", None)
            if isinstance(w, mx.array) and w.dtype in float_dtypes:
                return w.dtype
    return mx.float32


def _validate_hybrid_kv_wire(
    raw: bytes,
    kv_type: Any,
    shape: tuple[int, int, int],
    *,
    target_dtype: str = "float32",
) -> None:
    """Validate MHSP/CHSP wire KV framing & scales without materializing full FP32 arrays."""
    validate_hybrid_kv_bytes(raw, kv_type, shape)
    if target_dtype == "float16" and int(kv_type) == 1:
        n_pos, n_kv_heads, head_dim = shape
        n_blocks = n_pos * n_kv_heads * (head_dim // 32)
        buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
        scales_f32 = (
            np.ascontiguousarray(buf[:, :2])
            .view("<f2")
            .reshape(-1)
            .astype(np.float32)
        )
        risky = np.abs(scales_f32) > (65504.0 / 128.0)
        if np.any(risky):
            q_risky = buf[risky, 2:].view(np.int8).astype(np.float32)
            if float(np.max(np.abs(q_risky) * np.abs(scales_f32[risky, None]))) > 65504.0:
                raise MongrelKVCompatibilityError(
                    "Casting MongrelKV tensor to float16 would overflow to inf"
                )


def _check_finite_numpy(arr: np.ndarray, *, target_dtype: str = "float32") -> None:
    if not bool(np.all(np.isfinite(arr))):
        raise MongrelKVCompatibilityError("MongrelKV tensor contains non-finite value")
    if arr.size == 0:
        return
    if target_dtype == "float16":
        if float(np.max(np.abs(arr))) > 65504.0:
            raise MongrelKVCompatibilityError(
                "Casting MongrelKV tensor to float16 would overflow to inf"
            )
    elif target_dtype == "bfloat16":
        if float(np.max(np.abs(arr))) > 3.38953139e38:
            raise MongrelKVCompatibilityError(
                "Casting MongrelKV tensor to bfloat16 would overflow to inf"
            )


def _resolve_rapid_layer_rope_params(
    model: Any,
    layer_idx: int,
    head_dim: int,
    *,
    allow_mlx_inspect: bool = True,
) -> tuple[int, float, str, float]:
    """Resolve ``(rope_dim, rope_base, rope_type, factor)`` with flat/nested rope_scaling.

    When ``allow_mlx_inspect=False`` (route pre-flight on the asyncio event loop),
    inspects only Python attributes and config dicts — never touches MLX arrays
    or Metal streams.
    """
    layers = _resolve_model_layers(model)
    if layers is None or layer_idx >= len(layers):
        raise MongrelKVCompatibilityError(
            f"Cannot resolve RoPE parameters for layer {layer_idx}"
        )
    layer = layers[layer_idx]
    attn = getattr(layer, "self_attn", None) or getattr(layer, "mixer", None)
    if attn is None:
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} has no attention module for RoPE rebasing"
        )
    lm = (
        getattr(model, "_language_model", None)
        or getattr(model, "language_model", None)
        or getattr(model, "_model", None)
    )
    cfg = (
        getattr(attn, "config", None)
        or getattr(attn, "args", None)
        or getattr(lm, "config", None)
        or getattr(lm, "args", None)
        or getattr(getattr(model, "args", None), "text_config", None)
        or getattr(model, "args", None)
        or getattr(model, "config", None)
    )
    model_type = str(
        getattr(model, "model_type", "")
        or getattr(cfg, "model_type", "")
        or ""
    ).lower()
    if model_type in ("nemotron_h", "nemotron_h_puzzle", "nemotron_h_omni"):
        return 0, 10000.0, "none", 1.0
    if (
        getattr(attn, "k_norm_after_rope", False)
        or getattr(attn, "has_k_norm_after_rope", False)
        or (cfg is not None and getattr(cfg, "has_k_norm_after_rope", False))
    ):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} applies K-norm after RoPE; non-zero RoPE delta is unsupported"
        )
    rope = getattr(attn, "rope", None)
    if rope is None:
        return 0, 10000.0, "none", 1.0

    is_sliding = getattr(attn, "is_sliding", False)
    key = "sliding_attention" if is_sliding else "full_attention"
    rp: dict[str, Any] | None = None
    if cfg is not None:
        for attr_name in ("rope_parameters", "rope_scaling"):
            raw_rp = getattr(cfg, attr_name, None)
            if not isinstance(raw_rp, dict):
                continue
            nested = raw_rp.get(key)
            if isinstance(nested, dict):
                rp = nested
                break
            if (
                "type" in raw_rp
                or "rope_type" in raw_rp
                or "rope_theta" in raw_rp
                or "partial_rotary_factor" in raw_rp
                or "factor" in raw_rp
            ):
                rp = raw_rp
                break

    if isinstance(rp, dict):
        rtype = str(rp.get("type") or rp.get("rope_type", "default")).lower()
        if (
            float(rp.get("ext_factor", 0.0)) != 0.0
            or float(rp.get("mscale", 1.0)) != 1.0
            or float(rp.get("mscale_all_dim", 1.0)) != 1.0
            or rp.get("beta_fast") is not None
            or rp.get("beta_slow") is not None
        ):
            raise MongrelKVCompatibilityError(
                f"Non-zero pos_offset is unsupported for YaRN/mscale RoPE on layer {layer_idx}"
            )
        if rtype not in ("default", "linear", "proportional"):
            raise MongrelKVCompatibilityError(
                f"Non-zero pos_offset is unsupported for RoPE type {rtype!r}"
            )
        raw_factor = rp.get("factor", 1.0)
        factor = float(raw_factor)
        if not np.isfinite(factor) or factor <= 0.0:
            raise MongrelKVCompatibilityError(
                f"Invalid RoPE scaling factor {raw_factor!r} on layer {layer_idx}"
            )
        if rtype == "default" and "factor" in rp and factor != 1.0:
            raise MongrelKVCompatibilityError(
                f"Unsupported RoPE factor {factor!r} for rope_type='default' on layer {layer_idx}"
            )
        raw_base = rp.get("rope_theta")
        if raw_base is None and cfg is not None:
            raw_base = getattr(cfg, "rope_theta", None)
        if raw_base is None:
            raw_base = getattr(rope, "base", 10000.0)
        base = float(raw_base)
        raw_prf = rp.get("partial_rotary_factor")
        if raw_prf is not None:
            r_dim = int(round(head_dim * float(raw_prf)))
        elif (
            cfg is not None and getattr(cfg, "partial_rotary_factor", None) is not None
        ):
            r_dim = int(round(head_dim * float(cfg.partial_rotary_factor)))
        elif getattr(rope, "dims", None) is not None:
            r_dim = int(rope.dims)
        else:
            r_dim = int(head_dim)
        if rtype == "proportional":
            return r_dim, base, "proportional", factor
        traditional = bool(
            getattr(rope, "traditional", getattr(cfg, "rope_traditional", False))
        )
        return (
            r_dim,
            base,
            "traditional" if traditional else "neox",
            factor if rtype == "linear" else 1.0,
        )

    if allow_mlx_inspect:
        return _infer_layer_rope_params(model, layer_idx, head_dim)

    rope_cls = type(rope).__name__
    if rope_cls == "RoPE":
        traditional = bool(getattr(rope, "traditional", False))
        base = float(getattr(rope, "base", 10000.0))
        scale = float(getattr(rope, "scale", 1.0))
        return (
            int(rope.dims),
            base,
            "traditional" if traditional else "neox",
            1.0 / scale if scale > 0 else 1.0,
        )
    if rope_cls == "ProportionalRoPE":
        dims = int(getattr(rope, "dims", head_dim))
        return dims, 1_000_000.0, "proportional", 1.0
    raise MongrelKVCompatibilityError(
        f"Non-zero pos_offset is unsupported for RoPE class {rope_cls!r}"
    )


def _check_runtime_compatibility(engine: Any) -> None:
    """Fail closed if diffusion, MLLM-only, live KV quantization, or speculative decoding is active."""
    if (
        getattr(engine, "is_text_diffusion", False) is True
        or getattr(engine, "_diffusion_family", None) is not None
        or getattr(engine, "diffusion_family", None) is not None
    ):
        raise HTTPException(
            status_code=400,
            detail="MongrelKV injection is not supported with diffusion models.",
        )
    if (
        getattr(engine, "_is_mllm", False)
        and getattr(engine, "_engine", None) is None
        and getattr(engine, "_mllm_scheduler", None) is not None
    ):
        raise HTTPException(
            status_code=400,
            detail="MongrelKV page injection is not supported on the MLLM-only scheduler path",
        )
    sched = None
    inner = getattr(engine, "_engine", None)
    if inner is not None:
        sched = getattr(inner, "scheduler", None)
        if sched is None and getattr(inner, "engine", None) is not None:
            sched = getattr(inner.engine, "scheduler", None)
    if sched is None:
        sched = getattr(engine, "scheduler", None)
    if sched is None:
        return
    if getattr(sched, "_live_kv_quant", None) is not None:
        raise HTTPException(
            status_code=400,
            detail="MongrelKV injection is unsupported when live KV cache quantization is enabled",
        )
    scfg = getattr(sched, "config", None)
    spec_mode = getattr(scfg, "spec_decode", "none") if scfg is not None else "none"
    suffix_on = (
        bool(getattr(scfg, "enable_suffix_decoding", False))
        if scfg is not None
        else False
    )
    if (
        spec_mode not in (None, "none")
        or suffix_on
        or getattr(sched, "spec_decode_runtime_method", None) is not None
    ):
        raise HTTPException(
            status_code=400,
            detail="MongrelKV injection is unsupported when speculative decoding is enabled",
        )


def _is_mla_latent_attention(attn: Any) -> bool:
    """Return True for compressed-latent MLA attention modules caching `(c_kv, k_pe)` in KVCache."""
    if attn is None:
        return False
    kv_lora_rank = getattr(attn, "kv_lora_rank", None)
    qk_rope_head_dim = getattr(attn, "qk_rope_head_dim", None)
    if (
        isinstance(kv_lora_rank, bool)
        or not isinstance(kv_lora_rank, int)
        or kv_lora_rank <= 0
    ):
        return False
    if (
        isinstance(qk_rope_head_dim, bool)
        or not isinstance(qk_rope_head_dim, int)
        or qk_rope_head_dim < 0
    ):
        return False
    if getattr(attn, "indexer", None) is not None:
        return False
    has_latent_proj = (
        getattr(attn, "embed_q", None) is not None
        and getattr(attn, "unembed_out", None) is not None
    )
    return has_latent_proj or getattr(attn, "is_mla_latent_cache", False) is True


def _get_mla_layer_dims(attn: Any) -> tuple[int, int]:
    """Return `(kv_lora_rank, qk_rope_head_dim)` for a validated MLA attention module."""
    if not _is_mla_latent_attention(attn):
        raise MongrelKVCompatibilityError(
            f"Attention module {type(attn).__name__} is not a supported compressed-latent MLA layer"
        )
    return int(attn.kv_lora_rank), int(attn.qk_rope_head_dim)


def _parse_manifest_mla_split(
    manifest: Mapping[str, Any] | None,
) -> tuple[int, int] | None:
    """Parse strict `engine_post_rope<delim>mla_<R>_<P>` from manifest position_contract (fail closed)."""
    if not isinstance(manifest, Mapping):
        return None
    pc = manifest.get("position_contract")
    if pc is None or pc == "":
        return None
    if not isinstance(pc, str):
        raise MongrelKVCompatibilityError(
            f"Malformed MLA position_contract (expected string): {pc!r}"
        )
    stripped = pc.strip()
    if not stripped:
        return None
    lower = stripped.lower()
    prefix = "engine_post_rope"
    if lower == prefix:
        return None
    if not lower.startswith(prefix):
        raise MongrelKVCompatibilityError(
            f"MLA position_contract must declare 'engine_post_rope' post-RoPE basis, got {pc!r}"
        )
    rest = stripped[len(prefix) :]
    if not rest or rest[0] not in (":", "/", ";", " "):
        raise MongrelKVCompatibilityError(
            f"Malformed MLA position_contract split declaration: {pc!r}"
        )
    suffix = rest[1:].strip()
    suffix_low = suffix.lower()
    marker = "mla_"
    if not suffix_low.startswith(marker):
        raise MongrelKVCompatibilityError(
            f"Malformed MLA position_contract split declaration: {pc!r}"
        )
    if suffix_low.find(marker, len(marker)) >= 0:
        raise MongrelKVCompatibilityError(
            f"Conflicting multiple MLA split declarations in position_contract: {pc!r}"
        )
    parts = suffix[len(marker) :].split("_")
    if (
        len(parts) != 2
        or not (1 <= len(parts[0]) <= 6)
        or not (1 <= len(parts[1]) <= 6)
        or not parts[0].isascii()
        or not parts[1].isascii()
        or not parts[0].isdigit()
        or not parts[1].isdigit()
    ):
        raise MongrelKVCompatibilityError(
            f"Malformed MLA position_contract split declaration: {pc!r}"
        )
    r_val, p_val = int(parts[0]), int(parts[1])
    if r_val <= 0:
        raise MongrelKVCompatibilityError(
            f"Invalid MLA kv_lora_rank in position_contract: {pc!r}"
        )
    return r_val, p_val


def _validate_mla_layer_split(
    lid: int,
    *,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    layer_head_dim: int,
    layer_quant: Any,
    manifest: Mapping[str, Any] | None = None,
) -> None:
    """Enforce fail-closed MLA `(kv_lora_rank, qk_rope_head_dim)` split compatibility."""
    exp_mla_hd = kv_lora_rank + qk_rope_head_dim
    if int(layer_head_dim) != exp_mla_hd:
        raise MongrelKVCompatibilityError(
            f"MKKV generic_mla layer {lid} head_dim={layer_head_dim} != "
            f"model kv_lora_rank+qk_rope_head_dim ({kv_lora_rank}+{qk_rope_head_dim}={exp_mla_hd})"
        )
    declared_split = _parse_manifest_mla_split(manifest)
    if layer_quant == KvQuantKind.MLA_INT4_G32_FWHT_B512:
        if (
            kv_lora_rank != MLA_B512_ROT_DIM
            or qk_rope_head_dim != (MLA_B512_HEAD_DIM - MLA_B512_ROT_DIM)
        ):
            raise MongrelKVCompatibilityError(
                f"MKKV generic_mla layer {lid} quant mla_int4_g32_fwht_b512 requires exact "
                f"(kv_lora_rank=512, qk_rope_head_dim=64), got ({kv_lora_rank}, {qk_rope_head_dim})"
            )
        if declared_split is not None and declared_split != (
            kv_lora_rank,
            qk_rope_head_dim,
        ):
            raise MongrelKVCompatibilityError(
                f"MKKV generic_mla layer {lid} manifest split {declared_split} != "
                f"model (kv_lora_rank={kv_lora_rank}, qk_rope_head_dim={qk_rope_head_dim})"
            )
        return
    if declared_split is None:
        raise MongrelKVCompatibilityError(
            f"MKKV generic_mla layer {lid} requires explicit manifest "
            f"position_contract='engine_post_rope:mla_{kv_lora_rank}_{qk_rope_head_dim}' "
            "to prevent cross-split (c_kv/k_pe) corruption"
        )
    if declared_split != (kv_lora_rank, qk_rope_head_dim):
        raise MongrelKVCompatibilityError(
            f"MKKV generic_mla layer {lid} manifest split {declared_split} != "
            f"model (kv_lora_rank={kv_lora_rank}, qk_rope_head_dim={qk_rope_head_dim})"
        )


def _rebase_mkkv_page_for_delta(
    model: Any,
    page: Any,
    *,
    delta_pos: int,
) -> Any:
    """Return a copy of an MKKV page with Keys (or MLA k_pe) rotated by ``delta_pos`` in FP64."""
    if delta_pos == 0:
        return page
    is_mla = bool(getattr(page, "is_mla", False))
    model_layers = _resolve_model_layers(model) if is_mla else None
    new_layers = []
    for layer in page.layers:
        if layer.k is not None:
            k_src = layer.k
            v_src = layer.v
        elif hasattr(layer, "dequantize"):
            if _callable_accepts_kwarg(layer.dequantize, "scope"):
                k_src, v_src = layer.dequantize(
                    page.n_tokens, page.n_kv_heads, scope=page.scope
                )
            else:
                k_src, v_src = layer.dequantize(page.n_tokens, page.n_kv_heads)
        else:
            raise MongrelKVCompatibilityError(
                f"MKKV layer {layer.layer_id} missing K/V data for RoPE rebasing"
            )
        if is_mla:
            if model_layers is None or layer.layer_id >= len(model_layers):
                raise MongrelKVCompatibilityError(
                    f"Cannot resolve MLA dims for layer {layer.layer_id}"
                )
            kv_lora_rank, qk_rope_head_dim = _get_mla_layer_dims(
                getattr(model_layers[layer.layer_id], "self_attn", None)
            )
            c_kv = np.ascontiguousarray(k_src[..., :kv_lora_rank], dtype=np.float32)
            if qk_rope_head_dim > 0:
                r_dim, r_base, r_type, r_factor = _resolve_rapid_layer_rope_params(
                    model, layer.layer_id, qk_rope_head_dim, allow_mlx_inspect=True
                )
                k_pe_rot = rebase_partial_rope_keys(
                    np.ascontiguousarray(k_src[..., kv_lora_rank:], dtype=np.float32),
                    delta_pos=delta_pos,
                    rope_dim=r_dim,
                    rope_base=r_base,
                    rope_type=r_type,
                    factor=r_factor,
                )
                k_rot = np.ascontiguousarray(
                    np.concatenate([c_kv, k_pe_rot], axis=-1), dtype=np.float32
                )
            else:
                k_rot = c_kv
            v_src = None
        else:
            r_dim, r_base, r_type, r_factor = _resolve_rapid_layer_rope_params(
                model, layer.layer_id, layer.head_dim, allow_mlx_inspect=True
            )
            k_rot = rebase_partial_rope_keys(
                k_src,
                delta_pos=delta_pos,
                rope_dim=r_dim,
                rope_base=r_base,
                rope_type=r_type,
                factor=r_factor,
            )
        if hasattr(layer, "_k"):
            new_layers.append(
                replace(
                    layer,
                    _k=k_rot,
                    _v=v_src,
                    k_data=None,
                    v_data=None,
                    k_scales_f16=None,
                    v_scales_f16=None,
                )
            )
        else:
            new_layers.append(
                replace(
                    layer,
                    k=k_rot,
                    v=v_src,
                    k_data=None,
                    v_data=None,
                    k_scales_f16=None,
                    v_scales_f16=None,
                )
            )
    return replace(page, layers=tuple(new_layers))


def _classify_model_layer_for_mkkv(ml: Any) -> str:
    """Classify a model layer purely from Python attributes (no MLX ops)."""
    bt = getattr(ml, "block_type", None)
    if isinstance(bt, str):
        bt = bt.lower()
    if bt == "m" or getattr(ml, "mamba", None) is not None:
        return "recurrent"
    if bt in ("e", "-"):
        return "other"
    ltype = getattr(ml, "layer_type", None)
    if ltype == "linear_attention" or getattr(ml, "linear_attn", None) is not None:
        return "recurrent"
    attn = getattr(ml, "self_attn", None) or getattr(ml, "mixer", None)
    if attn is not None and getattr(attn, "kv_lora_rank", None) is not None:
        return "mla_attention" if _is_mla_latent_attention(attn) else "other"
    if attn is not None and getattr(attn, "compressor", None) is not None:
        return "other"
    if bt in ("*", "a"):
        return "full_attention"
    if ltype == "sliding_attention":
        return "sliding_attention"
    if ltype == "full_attention":
        return "full_attention"
    if attn is None:
        return "other"
    if not hasattr(attn, "n_kv_heads") and not hasattr(attn, "num_key_value_heads"):
        if any(
            hasattr(attn, attr)
            for attr in ("conv1d", "ssm_state_size", "A_log", "dt_bias")
        ):
            return "recurrent"
        return "other"
    if getattr(attn, "is_sliding", False):
        return "sliding_attention"
    return "full_attention"


def _is_looped_model(model: Any) -> bool:
    """Return True if the model or its config declares looped/recurrent-depth execution."""
    candidates = [model]
    lm = (
        getattr(model, "_language_model", None)
        or getattr(model, "language_model", None)
        or getattr(model, "_model", None)
    )
    if lm is not None:
        candidates.append(lm)
    for root in (model, lm):
        if root is None:
            continue
        for attr in ("args", "config"):
            cfg = getattr(root, attr, None)
            if cfg is not None:
                candidates.append(cfg)
                for sub in ("text", "text_config"):
                    nested = (
                        cfg.get(sub)
                        if isinstance(cfg, Mapping)
                        else getattr(cfg, sub, None)
                    )
                    if nested is not None:
                        candidates.append(nested)
    for obj in candidates:
        for attr in ("is_looped", "looped"):
            val = obj.get(attr, False) if isinstance(obj, Mapping) else getattr(obj, attr, False)
            if val is True:
                return True
        for attr in ("loop_count", "num_loops", "recurrent_depth", "num_recurrent_steps"):
            val = obj.get(attr, None) if isinstance(obj, Mapping) else getattr(obj, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                return True
        loop_obj = obj.get("loop", None) if isinstance(obj, Mapping) else getattr(obj, "loop", None)
        if loop_obj is not None and getattr(loop_obj, "active", False) is True:
            return True
    return False


def _concrete_layer_count(model: Any, model_layers: Sequence[Any]) -> int:
    total = len(model_layers)
    lm = (
        getattr(model, "_language_model", None)
        or getattr(model, "language_model", None)
        or getattr(model, "_model", None)
    )
    for holder in (
        model,
        getattr(model, "model", None),
        lm,
        getattr(lm, "model", None) if lm is not None else None,
    ):
        if holder is None:
            continue
        first_shared = getattr(holder, "first_kv_shared_layer_idx", None)
        if isinstance(first_shared, int) and not isinstance(first_shared, bool) and 0 < first_shared < total:
            return first_shared
    args = (
        getattr(lm, "args", None)
        or getattr(lm, "config", None)
        or getattr(model, "args", None)
        or getattr(model, "config", None)
    )
    if args is None:
        inner = getattr(model, "model", None)
        if inner is not None:
            args = getattr(inner, "args", None) or getattr(inner, "config", None)
    text_args = (
        (args.get("text") or args.get("text_config") or args)
        if isinstance(args, Mapping)
        else (getattr(args, "text", None) or getattr(args, "text_config", None) or args)
    )
    shared = (
        text_args.get("num_kv_shared_layers", 0)
        if isinstance(text_args, Mapping)
        else (getattr(text_args, "num_kv_shared_layers", 0) if text_args is not None else 0)
    )
    if isinstance(shared, int) and not isinstance(shared, bool) and 0 < shared < total:
        return total - shared
    return total


def describe_rapid_mongrelkv_capabilities(model: Any) -> MongrelKVCapabilities:
    """Dynamically inspect a loaded MLX model's MongrelKV + Hybrid capabilities (zero MLX ops)."""
    lm = (
        getattr(model, "_language_model", None)
        or getattr(model, "language_model", None)
        or getattr(model, "_model", None)
    )
    model_type = str(
        getattr(model, "model_type", "")
        or getattr(getattr(model, "args", None), "model_type", "")
        or getattr(getattr(model, "config", None), "model_type", "")
        or getattr(lm, "model_type", "")
        or getattr(getattr(lm, "args", None), "model_type", "")
        or getattr(getattr(lm, "config", None), "model_type", "")
        or ""
    )
    layers = _resolve_model_layers(model) if model is not None else None
    if not layers:
        return MongrelKVCapabilities(
            arch_family="unsupported",
            model_type=model_type,
            supports_mkkv=False,
            supports_mhsp=False,
            supports_chsp=False,
            supports_inject=False,
            supports_extract=False,
            is_looped=False,
            concrete_layers=0,
        )

    looped = _is_looped_model(model)
    concrete = _concrete_layer_count(model, layers)
    global_ids: list[int] = []
    swa_ids: list[int] = []
    gdn_ids: list[int] = []
    mamba_ids: list[int] = []
    mla_ids: list[int] = []
    ple_idx: int | None = None
    for i in range(concrete):
        ml = layers[i]
        bt = getattr(ml, "block_type", None)
        if isinstance(bt, str):
            bt = bt.lower()
        if bt == "m" or getattr(ml, "mamba", None) is not None:
            mamba_ids.append(i)
        elif getattr(ml, "layer_type", None) == "linear_attention" or getattr(ml, "linear_attn", None) is not None:
            gdn_ids.append(i)
        else:
            kind = _classify_model_layer_for_mkkv(ml)
            if kind == "full_attention":
                global_ids.append(i)
            elif kind == "sliding_attention":
                swa_ids.append(i)
            elif kind == "mla_attention":
                mla_ids.append(i)
            elif kind == "recurrent":
                mamba_ids.append(i)
        if getattr(ml, "ple", None) is not None and ple_idx is None:
            ple_idx = i

    g_tuple = tuple(global_ids)
    s_tuple = tuple(swa_ids)
    mla_tuple = tuple(mla_ids)
    all_attn = tuple(sorted(global_ids + swa_ids))
    matched_scopes: list[str] = []
    if (
        not looped
        and mla_ids
        and len(mla_ids) == concrete
        and not global_ids
        and not swa_ids
        and not gdn_ids
        and not mamba_ids
    ):
        g_tuple = mla_tuple
        if 1 <= len(mla_ids) <= MAX_GENERIC_GLOBAL_LAYERS:
            matched_scopes.append(GENERIC_MLA_SCOPE)
    elif not looped and not gdn_ids and not mamba_ids and not mla_ids and global_ids:
        for scope_name, scope_layers in SCOPE_LAYERS.items():
            if tuple(scope_layers) == g_tuple:
                matched_scopes.append(scope_name)
        for scope_name, scope_layers in SCOPE_LAYERS.items():
            st = tuple(scope_layers)
            if all_attn and st == all_attn and scope_name not in matched_scopes:
                matched_scopes.append(scope_name)
        if 1 <= len(global_ids) <= MAX_GENERIC_GLOBAL_LAYERS:
            matched_scopes.append(GENERIC_GLOBAL_SCOPE)

    if looped:
        arch = "looped_unsupported"
    elif (
        mla_ids
        and len(mla_ids) == concrete
        and not global_ids
        and not swa_ids
        and not gdn_ids
        and not mamba_ids
    ):
        arch = "deepseek_mla"
    elif gdn_ids and not mamba_ids and not swa_ids and not mla_ids:
        arch = "qwen4_hybrid"
    elif mamba_ids and not gdn_ids and not swa_ids and not mla_ids:
        arch = "nemotron_h_cascade"
    elif swa_ids and global_ids and not gdn_ids and not mamba_ids and not mla_ids:
        arch = "gemma4"
    elif global_ids and not swa_ids and not gdn_ids and not mamba_ids and not mla_ids:
        arch = "standard_transformer"
    else:
        arch = "unsupported"

    supports_mkkv = bool(not looped and matched_scopes)
    supports_mhsp = bool(not looped and arch == "qwen4_hybrid")
    supports_chsp = bool(not looped and arch == "nemotron_h_cascade")
    any_sup = supports_mkkv or supports_mhsp or supports_chsp

    return MongrelKVCapabilities(
        arch_family=arch,
        model_type=model_type,
        supports_mkkv=supports_mkkv,
        supports_mhsp=supports_mhsp,
        supports_chsp=supports_chsp,
        supports_inject=any_sup,
        supports_extract=any_sup,
        is_looped=looped,
        concrete_layers=concrete,
        global_layers=g_tuple,
        swa_layers=s_tuple,
        gdn_layers=tuple(gdn_ids),
        mamba2_layers=tuple(mamba_ids),
        mla_layers=mla_tuple,
        ple_layer_index=ple_idx,
        supported_mkkv_scopes=tuple(matched_scopes),
    )


def validate_rapid_mongrelkv_compatibility(
    model: Any,
    loaded: Any,
    *,
    pos_offset: int = 0,
    num_prompt_tokens: int | None = None,
) -> None:
    """Validate page-to-model compatibility purely in Python/NumPy (zero MLX ops).

    Safe to call on the FastAPI asyncio event-loop thread on macOS Apple Silicon
    without touching Metal streams or double-hydrating MLX caches.
    """
    if not HAS_MONGRELKV:
        raise MongrelKVCompatibilityError(
            "MongrelKV requires both 'mongrelkv' and 'mongrelkv-mlx' packages"
        )
    if _is_looped_model(model):
        raise MongrelKVCompatibilityError(
            "MongrelKV page hydration is unsupported for looped/recurrent-depth models"
        )
    if (
        isinstance(pos_offset, bool)
        or not isinstance(pos_offset, int)
        or pos_offset < 0
    ):
        raise MongrelKVCompatibilityError(
            f"pos_offset must be a non-negative integer, got {pos_offset!r}"
        )
    if num_prompt_tokens is not None:
        if num_prompt_tokens <= 0:
            raise MongrelKVCompatibilityError("Prompt must contain at least one token")
        if pos_offset >= num_prompt_tokens:
            raise MongrelKVCompatibilityError(
                f"pos_offset ({pos_offset}) must be strictly less than prompt length ({num_prompt_tokens})"
            )

    page = loaded.page if isinstance(loaded, LoadedMongrelKVPage) else loaded
    captured_origin = _extract_captured_token_origin(loaded)
    model_layers = _resolve_model_layers(model)
    target_dtype = _infer_model_dtype_name_pure(model)

    if isinstance(page, MongrelKVPage):
        if model_layers is not None:
            concrete_n = _concrete_layer_count(model, model_layers)
            recurrent_lids = [
                i
                for i in range(concrete_n)
                if _classify_model_layer_for_mkkv(model_layers[i]) == "recurrent"
            ]
            if recurrent_lids:
                raise MongrelKVCompatibilityError(
                    f"Stateless MKKV pages cannot hydrate hybrid recurrent model with "
                    f"GDN/Mamba2 layers {recurrent_lids[:4]}; use MHSP or CHSP hybrid state pages"
                )
        is_mla = bool(getattr(page, "is_mla", False))
        if callable(expected_mkkv_layer_kv_lengths):
            for lv in page.layers:
                expected_mkkv_layer_kv_lengths(
                    page.scope, lv.quant, page.n_tokens, page.n_kv_heads, lv.head_dim
                )
        if pos_offset > 0 and page.has_local_layers:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset is unsupported for MKKV scopes containing local SWA layers"
            )
        if is_mla:
            if model_layers is None:
                raise MongrelKVCompatibilityError(
                    "Hydrating MKKV generic_mla (scope_id=9) pages requires a target compressed-latent MLA model"
                )
            if page.n_kv_heads != 1:
                raise MongrelKVCompatibilityError(
                    f"MKKV generic_mla requires n_kv_heads=1, got {page.n_kv_heads}"
                )
        n_layers = (
            _concrete_layer_count(model, model_layers)
            if model_layers is not None
            else getattr(getattr(model, "args", None), "num_hidden_layers", None)
        )
        delta_pos = pos_offset - captured_origin
        manifest_obj = (
            loaded.manifest
            if isinstance(loaded, LoadedMongrelKVPage)
            and isinstance(loaded.manifest, Mapping)
            else None
        )
        populated_set: set[int] = set()
        for lv in page.layers:
            lid = lv.layer_id
            if n_layers is not None and (lid < 0 or lid >= int(n_layers)):
                raise MongrelKVCompatibilityError(
                    f"MKKV layer_id {lid} out of range for model with {n_layers} concrete layers"
                )
            if lid in populated_set:
                raise MongrelKVCompatibilityError(f"Duplicate MKKV layer_id {lid}")
            if not is_mla and lv.quant in (
                KvQuantKind.MLA_INT4_G32_FWHT,
                KvQuantKind.MLA_INT4_G32_FWHT_B512,
            ):
                raise MongrelKVCompatibilityError(
                    f"MKKV layer {lid} uses MLA quant {lv.quant.label!r} on non-MLA scope {page.scope!r}"
                )
            if target_dtype == "float16" and getattr(page, "has_decoded_tensors", True):
                if lv.k is not None:
                    _check_finite_numpy(lv.k, target_dtype=target_dtype)
                if not is_mla and lv.v is not None:
                    _check_finite_numpy(lv.v, target_dtype=target_dtype)
            if model_layers is not None:
                ml = model_layers[lid]
                kind = _classify_model_layer_for_mkkv(ml)
                if is_mla:
                    if kind != "mla_attention":
                        raise MongrelKVCompatibilityError(
                            f"MKKV generic_mla layer {lid} cannot hydrate into non-MLA layer kind {kind!r}"
                        )
                    kv_lora_rank, qk_rope_head_dim = _get_mla_layer_dims(
                        getattr(ml, "self_attn", None)
                    )
                    _validate_mla_layer_split(
                        lid,
                        kv_lora_rank=kv_lora_rank,
                        qk_rope_head_dim=qk_rope_head_dim,
                        layer_head_dim=int(lv.head_dim),
                        layer_quant=lv.quant,
                        manifest=manifest_obj,
                    )
                    if delta_pos != 0 and qk_rope_head_dim > 0:
                        _resolve_rapid_layer_rope_params(
                            model, lid, qk_rope_head_dim, allow_mlx_inspect=False
                        )
                    populated_set.add(lid)
                    continue
                if kind == "recurrent":
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {lid} cannot hydrate into recurrent layer"
                    )
                if kind in ("other", "mla_attention"):
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {lid} cannot hydrate into {kind} layer"
                    )
                model_is_global = kind == "full_attention"
                if model_is_global != lv.is_global:
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {lid} is_global={lv.is_global} mismatches model layer kind {kind!r}"
                    )
                attn = getattr(ml, "self_attn", None) or getattr(ml, "mixer", None)
                if attn is not None:
                    m_nkv = getattr(attn, "n_kv_heads", None)
                    m_hd = getattr(attn, "head_dim", None)
                    if m_nkv is not None and int(m_nkv) != page.n_kv_heads:
                        raise MongrelKVCompatibilityError(
                            f"MKKV layer {lid} n_kv_heads={page.n_kv_heads} != model {m_nkv}"
                        )
                    if m_hd is not None and int(m_hd) != lv.head_dim:
                        raise MongrelKVCompatibilityError(
                            f"MKKV layer {lid} head_dim={lv.head_dim} != model {m_hd}"
                        )
            if delta_pos != 0:
                if not lv.is_global:
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {lid} is marked non-global; "
                        f"non-zero RoPE delta ({delta_pos}) is unsupported"
                    )
                _resolve_rapid_layer_rope_params(
                    model, lid, lv.head_dim, allow_mlx_inspect=False
                )
            populated_set.add(lid)

        if model_layers is not None:
            concrete_n = _concrete_layer_count(model, model_layers)
            if is_mla:
                non_mla = [
                    lid
                    for lid in range(concrete_n)
                    if _classify_model_layer_for_mkkv(model_layers[lid]) != "mla_attention"
                ]
                if non_mla:
                    raise MongrelKVCompatibilityError(
                        f"MKKV generic_mla (scope_id=9) requires a pure compressed-latent MLA model; "
                        f"unsupported non-MLA concrete layer(s) {non_mla[:4]} present"
                    )
                model_mlas = set(range(concrete_n))
                if populated_set != model_mlas:
                    raise MongrelKVCompatibilityError(
                        f"MKKV generic_mla layer set {sorted(populated_set)} does not cover "
                        f"all model MLA layers {sorted(model_mlas)}"
                    )
                return
            final_offsets_by_type: dict[str, set[int]] = {}
            for lid in range(concrete_n):
                ml = model_layers[lid]
                kind = _classify_model_layer_for_mkkv(ml)
                if kind not in ("full_attention", "sliding_attention"):
                    continue
                final_off = (
                    (pos_offset + page.n_tokens) if lid in populated_set else pos_offset
                )
                final_offsets_by_type.setdefault(kind, set()).add(final_off)
            for kind, offs in final_offsets_by_type.items():
                if len(offs) > 1:
                    raise MongrelKVCompatibilityError(
                        f"Partial scope {page.scope!r} leaves {kind} layers at inconsistent offsets {sorted(offs)}"
                    )
            if "full_attention" in final_offsets_by_type and (
                pos_offset + page.n_tokens
            ) not in final_offsets_by_type["full_attention"]:
                raise MongrelKVCompatibilityError(
                    f"MKKV page scope {page.scope!r} does not populate global attention layers"
                )
        return

    if isinstance(page, Qwen4StatePage):
        if pos_offset != 0:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset is unsupported for hybrid recurrent-state pages"
            )
        if captured_origin != 0:
            raise MongrelKVCompatibilityError(
                "MHSP hybrid-state manifests require captured_token_origin to be unset or 0"
            )
        hdr = page.header
        n_pos = page.envelope.n_pos
        if model_layers is None or len(model_layers) != hdr.n_layers:
            raise MongrelKVCompatibilityError(
                f"MHSP n_layers={hdr.n_layers} != model layers "
                f"{len(model_layers) if model_layers is not None else 0}"
            )
        raw_args = getattr(model, "args", None)
        text_args = getattr(raw_args, "text", None) or raw_args
        if text_args is not None:
            for attr, exp in (
                ("hidden_size", hdr.hidden),
                ("vocab_size", hdr.vocab),
                ("hc_count", hdr.hc),
                ("ple_conv_kernel_size", hdr.ple_conv_k),
                ("ngram_size", hdr.ple_ngram),
            ):
                val = getattr(text_args, attr, None)
                if val is not None and int(val) != exp:
                    raise MongrelKVCompatibilityError(
                        f"MHSP {attr}={exp} mismatches model {val}"
                    )
        model_ple_indices = [
            i
            for i, ml in enumerate(model_layers)
            if getattr(ml, "ple", None) is not None
        ]
        if model_ple_indices:
            if model_ple_indices != [hdr.ple_index]:
                raise MongrelKVCompatibilityError(
                    f"MHSP ple_index={hdr.ple_index} mismatches model PLE layer(s) {model_ple_indices}"
                )
            ple_mod = model_layers[hdr.ple_index].ple
            if int(getattr(ple_mod, "d", hdr.hidden)) != hdr.hidden:
                raise MongrelKVCompatibilityError(
                    f"MHSP hidden={hdr.hidden} mismatches model PLE d={ple_mod.d}"
                )
            if int(getattr(ple_mod, "hc", hdr.hc)) != hdr.hc:
                raise MongrelKVCompatibilityError(
                    f"MHSP hc={hdr.hc} mismatches model PLE hc={ple_mod.hc}"
                )
            exp_conv_len = (hdr.ple_conv_k - 1) * hdr.ple_ngram
            if (
                int(getattr(ple_mod, "short_conv_state_len", exp_conv_len))
                != exp_conv_len
            ):
                raise MongrelKVCompatibilityError(
                    f"MHSP PLE conv length {exp_conv_len} mismatches model {ple_mod.short_conv_state_len}"
                )
            if hasattr(ple_mod, "ple_embedding") and (
                int(getattr(ple_mod.ple_embedding, "ngram_size", hdr.ple_ngram))
                != hdr.ple_ngram
            ):
                raise MongrelKVCompatibilityError(
                    f"MHSP ple_ngram={hdr.ple_ngram} mismatches model {ple_mod.ple_embedding.ngram_size}"
                )

        mhsp_decoded = bool(getattr(page, "tensors_decoded", True))
        if mhsp_decoded:
            if page.tok_hist is not None and len(page.tok_hist) > 0:
                if int(np.min(page.tok_hist)) < 0 or (
                    hdr.vocab > 0 and int(np.max(page.tok_hist)) >= hdr.vocab
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP tok_hist contains out-of-range token IDs for vocab={hdr.vocab}"
                    )
            if page.ple_conv is not None:
                _check_finite_numpy(page.ple_conv, target_dtype=target_dtype)
            if page.last_h_nextn is not None:
                _check_finite_numpy(page.last_h_nextn, target_dtype="float32")
        seen_mhsp_lids: set[int] = set()
        seen_mtp = False
        ple_hydrated = False
        for layer in page.layers:
            row = layer.row
            ltype = row.layer_type
            if ltype == MHSP_LAYER_TYPE_MTP:
                if seen_mtp:
                    raise MongrelKVCompatibilityError("Duplicate MHSP MTP layer row")
                seen_mtp = True
                continue
            lid = row.layer_id
            if lid < 0 or lid >= hdr.n_layers:
                raise MongrelKVCompatibilityError(
                    f"MHSP layer_id {lid} out of range for model with {hdr.n_layers} layers"
                )
            if lid in seen_mhsp_lids:
                raise MongrelKVCompatibilityError(f"Duplicate MHSP layer_id {lid}")
            seen_mhsp_lids.add(lid)
            ml = model_layers[lid]
            if ltype == MHSP_LAYER_TYPE_QSA:
                attn = getattr(ml, "self_attn", None)
                if attn is None:
                    raise MongrelKVCompatibilityError(
                        f"Model layer {lid} is not a QSA attention layer"
                    )
                if (
                    int(attn.n_kv_heads) != hdr.n_kv_heads
                    or int(attn.head_dim) != hdr.head_dim
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} KV geometry mismatches model"
                    )
                idx_mod = getattr(attn, "indexer", None)
                if idx_mod is not None:
                    if int(idx_mod.head_dim) != hdr.idx_hd:
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} indexer head_dim={hdr.idx_hd} != model {idx_mod.head_dim}"
                        )
                    if int(idx_mod.compress_ratio) != hdr.idx_kpool:
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} idx_kpool={hdr.idx_kpool} != model {idx_mod.compress_ratio}"
                        )
                    if row.pool_stride != int(idx_mod.compress_ratio):
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} pool_stride={row.pool_stride} != model {idx_mod.compress_ratio}"
                        )
                    if mhsp_decoded:
                        if layer.indexer is None:
                            raise MongrelKVCompatibilityError(
                                f"MHSP QSA layer {lid} missing indexer state required by model"
                            )
                        _check_finite_numpy(layer.indexer.ring, target_dtype=target_dtype)
                        _check_finite_numpy(
                            layer.indexer.pooled_keys, target_dtype=target_dtype
                        )
                    elif (row.presence & MHSP_PRESENCE_INDEXER) == 0:
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} missing indexer state required by model"
                        )
                if mhsp_decoded:
                    if layer.k_bytes is None or layer.v_bytes is None:
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} is missing required K/V payload"
                        )
                    _validate_hybrid_kv_wire(
                        layer.k_bytes,
                        hdr.kv_type,
                        (n_pos, hdr.n_kv_heads, hdr.head_dim),
                        target_dtype=target_dtype,
                    )
                    _validate_hybrid_kv_wire(
                        layer.v_bytes,
                        hdr.kv_type,
                        (n_pos, hdr.n_kv_heads, hdr.head_dim),
                        target_dtype=target_dtype,
                    )
                elif (row.presence & MHSP_PRESENCE_KV) == 0:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} is missing required K/V payload"
                    )
            elif ltype == MHSP_LAYER_TYPE_GDN:
                lin = getattr(ml, "linear_attn", None)
                if lin is None:
                    raise MongrelKVCompatibilityError(
                        f"Model layer {lid} is not a GatedDeltaNet linear_attention layer"
                    )
                if (
                    int(lin.n_k) != hdr.gdn_nk
                    or int(lin.n_v) != hdr.gdn_nv
                    or int(lin.dk) != hdr.gdn_dk
                    or int(lin.dv) != hdr.gdn_dv
                    or int(lin.conv_kernel_size) != hdr.gdn_dconv
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP GDN layer {lid} geometry mismatches model"
                    )
                if mhsp_decoded:
                    has_state = (
                        layer.gdn is not None
                        and layer.gdn.conv_state is not None
                        and (
                            layer.gdn.state is not None
                            or getattr(layer.gdn, "raw_state_bytes", None) is not None
                        )
                    )
                    if not has_state:
                        raise MongrelKVCompatibilityError(
                            f"MHSP GDN layer {lid} is missing required conv_state or recurrent state"
                        )
                    _check_finite_numpy(layer.gdn.conv_state, target_dtype=target_dtype)
                    if layer.gdn.state is not None:
                        _check_finite_numpy(layer.gdn.state, target_dtype="float32")
                elif (row.presence & (MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV)) != (
                    MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP GDN layer {lid} is missing required conv_state or recurrent state"
                    )
                if lid == hdr.ple_index:
                    ple_hydrated = True
        if model_ple_indices and not ple_hydrated:
            raise MongrelKVCompatibilityError(
                f"MHSP did not populate model PLE layer {hdr.ple_index}"
            )
        return

    if isinstance(page, CascadeStatePage):
        if pos_offset != 0:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset is unsupported for hybrid recurrent-state pages"
            )
        if captured_origin != 0:
            raise MongrelKVCompatibilityError(
                "CHSP hybrid-state manifests require captured_token_origin to be unset or 0"
            )
        hdr = page.header
        n_pos = page.envelope.n_pos
        expected_entries = hdr.n_mamba + hdr.n_attn

        pattern_slots: list[str] = []
        if hdr.layer_pattern:
            try:
                pat_str = hdr.layer_pattern.decode("ascii")
            except UnicodeDecodeError as exc:
                raise MongrelKVCompatibilityError(
                    "CHSP layer_pattern must be valid ASCII"
                ) from exc
            for ch in pat_str:
                if ch == "M":
                    pattern_slots.append("M")
                elif ch in ("*", "A"):
                    pattern_slots.append("*")
                elif ch in ("E", "-"):
                    continue
                else:
                    raise MongrelKVCompatibilityError(
                        f"CHSP layer_pattern contains unsupported char {ch!r}"
                    )
            if len(pattern_slots) != expected_entries:
                raise MongrelKVCompatibilityError(
                    f"CHSP layer_pattern has {len(pattern_slots)} stateful layers != n_mamba+n_attn ({expected_entries})"
                )

        args = getattr(model, "args", None)
        if args is not None:
            for attr, exp in (
                ("mamba_num_heads", hdr.ssm_n_heads),
                ("mamba_head_dim", hdr.ssm_head_dim),
                ("ssm_state_size", hdr.ssm_state_size),
                ("conv_kernel", hdr.ssm_conv_kernel),
                ("n_groups", hdr.ssm_n_groups),
                ("num_key_value_heads", hdr.n_kv_heads),
            ):
                val = getattr(args, attr, None)
                if val is not None and int(val) != exp:
                    raise MongrelKVCompatibilityError(
                        f"CHSP {attr}={exp} mismatches model {val}"
                    )
            m_hd = getattr(args, "head_dim", None)
            if m_hd is None and getattr(args, "num_attention_heads", None):
                m_hd = int(args.hidden_size) // int(args.num_attention_heads)
            if m_hd is not None and int(m_hd) != hdr.head_dim:
                raise MongrelKVCompatibilityError(
                    f"CHSP head_dim={hdr.head_dim} mismatches model {m_hd}"
                )

        if model_layers is not None:
            model_slots: list[str] = []
            for ml in model_layers:
                bt = getattr(ml, "block_type", None)
                if isinstance(bt, str):
                    bt = bt.lower()
                if bt == "m":
                    model_slots.append("M")
                elif bt in ("*", "a"):
                    model_slots.append("*")
                elif bt in ("e", "-"):
                    continue
                else:
                    kind = _classify_model_layer_for_mkkv(ml)
                    if kind == "recurrent":
                        model_slots.append("M")
                    elif kind == "full_attention":
                        model_slots.append("*")
                    elif kind == "sliding_attention":
                        raise MongrelKVCompatibilityError(
                            "CHSP does not support sliding-window attention layers"
                        )
            if len(model_slots) != expected_entries:
                raise MongrelKVCompatibilityError(
                    f"CHSP expects {expected_entries} stateful layers ({hdr.n_mamba} Mamba + {hdr.n_attn} Attn), "
                    f"got {len(model_slots)}"
                )
            if (
                model_slots.count("M") != hdr.n_mamba
                or model_slots.count("*") != hdr.n_attn
            ):
                raise MongrelKVCompatibilityError(
                    f"CHSP slot count mismatch: model has ({model_slots.count('M')} Mamba, "
                    f"{model_slots.count('*')} Attn), expected ({hdr.n_mamba}, {hdr.n_attn})"
                )
            if pattern_slots and model_slots != pattern_slots:
                raise MongrelKVCompatibilityError(
                    "CHSP layer_pattern mismatches loaded model layer sequence"
                )

        if bool(getattr(page, "tensors_decoded", True)):
            for idx, mlayer in enumerate(page.mamba_layers):
                if mlayer.conv_state is None or (
                    mlayer.ssm_state is None
                    and getattr(mlayer, "raw_state_bytes", None) is None
                ):
                    raise MongrelKVCompatibilityError(
                        f"CHSP Mamba layer {idx} is missing required conv_state or ssm_state"
                    )
                _check_finite_numpy(mlayer.conv_state, target_dtype=target_dtype)
                if mlayer.ssm_state is not None:
                    _check_finite_numpy(mlayer.ssm_state, target_dtype="float32")
            for idx, alayer in enumerate(page.attn_layers):
                if alayer.k_bytes is None or alayer.v_bytes is None:
                    raise MongrelKVCompatibilityError(
                        f"CHSP attention layer {idx} is missing required K/V payload"
                    )
                _validate_hybrid_kv_wire(
                    alayer.k_bytes,
                    hdr.kv_type,
                    (n_pos, hdr.n_kv_heads, hdr.head_dim),
                    target_dtype=target_dtype,
                )
                _validate_hybrid_kv_wire(
                    alayer.v_bytes,
                    hdr.kv_type,
                    (n_pos, hdr.n_kv_heads, hdr.head_dim),
                    target_dtype=target_dtype,
                )
            if page.last_hidden is not None:
                _check_finite_numpy(page.last_hidden, target_dtype="float32")
        return

    raise MongrelKVCompatibilityError(
        f"Unsupported MongrelKV page type: {type(page).__name__}"
    )


def resolve_engine_mlx_model(engine: Any) -> Any:
    """Resolve the underlying MLX model (LLM, VLM adapter, or SharedTextModel) from a Rapid-MLX engine."""
    if getattr(engine, "_is_mllm", False):
        inner = getattr(engine, "_engine", None)
        if inner is not None:
            sched = getattr(inner, "scheduler", None)
            if sched is None and getattr(inner, "engine", None) is not None:
                sched = getattr(inner.engine, "scheduler", None)
            if sched is not None and getattr(sched, "model", None) is not None:
                return sched.model
    for attr in ("_adapter", "adapter"):
        adapter = getattr(engine, attr, None)
        if adapter is not None and not isinstance(adapter, (str, bytes, Path)):
            if any(
                getattr(adapter, field, None) is not None
                for field in ("layers", "model", "language_model", "_language_model", "_model")
            ):
                return adapter
    for attr in ("model", "_model"):
        model = getattr(engine, attr, None)
        if model is not None:
            return model
    inner = getattr(engine, "_engine", None)
    if inner is not None:
        sched = getattr(inner, "scheduler", None)
        if sched is None and getattr(inner, "engine", None) is not None:
            sched = getattr(inner.engine, "scheduler", None)
        if sched is not None and getattr(sched, "model", None) is not None:
            return sched.model
    return None


def _parse_mkkv_scope8_compat(
    blob: bytes,
    *,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: int | None = None,
    max_decoded_bytes: int | None = None,
) -> Any:
    """Parse canonical MKKV v1/v2 scope_id = 8 ('generic_global') pages via canonical mongrelkv."""
    eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
    eff_max_decoded = resolve_max_decoded_bytes(max_decoded_bytes)
    if len(blob) > eff_max_blob:
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"MKKV blob length {len(blob)} exceeds {eff_max_blob} bytes",
                _blob_limit_override_hint(len(blob)),
            )
        )
    extra: dict[str, Any] = {}
    if _callable_accepts_kwarg(parse_mongrelkv_page, "max_blob_bytes"):
        extra["max_blob_bytes"] = eff_max_blob
    has_dec = _callable_accepts_kwarg(parse_mongrelkv_page, "max_decoded_bytes")
    if has_dec:
        extra["max_decoded_bytes"] = eff_max_decoded
    elif max_decoded_bytes is not None or eff_max_decoded != int(MAX_DECODED_BYTES):
        raise MongrelKVCompatibilityError(
            "max_decoded_bytes enforcement is unsupported by the installed parse_mongrelkv_page; "
            "upgrade mongrelkv"
        )
    return parse_mongrelkv_page(
        blob, strict_bolt_geometry=strict_bolt_geometry, **extra
    )


def _encode_mkkv_scope8_compat(
    *,
    version: int,
    n_tokens: int,
    n_kv_heads: int,
    layers_kv: Mapping[int, tuple[np.ndarray, np.ndarray]],
    quant: Any = None,
    layer_quants: Mapping[int, Any] | None = None,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: int | None = None,
    max_decoded_bytes: int | None = None,
) -> bytes:
    """Encode canonical MKKV v1/v2 scope_id = 8 ('generic_global') wire bytes via canonical mongrelkv."""
    eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
    eff_max_decoded = resolve_max_decoded_bytes(max_decoded_bytes)
    if version == 1:
        qk = quant if isinstance(quant, KvQuantKind) else KvQuantKind.from_str(str(quant))
        _precheck_encode_mkkv_caps(
            version=1,
            scope=GENERIC_GLOBAL_SCOPE,
            n_tokens=n_tokens,
            n_kv_heads=n_kv_heads,
            layers_kv=layers_kv,
            layer_quants={int(lid): qk for lid in layers_kv.keys()},
            eff_max_blob=eff_max_blob,
            eff_max_decoded=eff_max_decoded,
        )
        extra: dict[str, Any] = {}
        if _callable_accepts_kwarg(encode_mkkv_v1, "max_blob_bytes"):
            extra["max_blob_bytes"] = eff_max_blob
        if _callable_accepts_kwarg(encode_mkkv_v1, "max_decoded_bytes"):
            extra["max_decoded_bytes"] = eff_max_decoded
        out = encode_mkkv_v1(
            scope=GENERIC_GLOBAL_SCOPE,
            quant=qk,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=strict_bolt_geometry,
            **extra,
        )
        if len(out) > eff_max_blob:
            raise MongrelKVValidationError(
                _format_ceiling_error(
                    f"MKKV wire blob size {len(out)} exceeds {eff_max_blob} bytes",
                    _blob_limit_override_hint(len(out)),
                )
            )
        return out
    if version == 2:
        assert layer_quants is not None
        lqs = {
            int(lid): (
                q if isinstance(q, KvQuantKind) else KvQuantKind.from_str(str(q))
            )
            for lid, q in layer_quants.items()
        }
        _precheck_encode_mkkv_caps(
            version=2,
            scope=GENERIC_GLOBAL_SCOPE,
            n_tokens=n_tokens,
            n_kv_heads=n_kv_heads,
            layers_kv=layers_kv,
            layer_quants=lqs,
            eff_max_blob=eff_max_blob,
            eff_max_decoded=eff_max_decoded,
        )
        extra = {}
        if _callable_accepts_kwarg(encode_mkkv_v2, "max_blob_bytes"):
            extra["max_blob_bytes"] = eff_max_blob
        if _callable_accepts_kwarg(encode_mkkv_v2, "max_decoded_bytes"):
            extra["max_decoded_bytes"] = eff_max_decoded
        out = encode_mkkv_v2(
            scope=GENERIC_GLOBAL_SCOPE,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            layer_quants=lqs,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=strict_bolt_geometry,
            **extra,
        )
        if len(out) > eff_max_blob:
            raise MongrelKVValidationError(
                _format_ceiling_error(
                    f"MKKV wire blob size {len(out)} exceeds {eff_max_blob} bytes",
                    _blob_limit_override_hint(len(out)),
                )
            )
        return out
    raise MongrelKVValidationError(f"Unsupported MKKV version {version}")


def _load_mongrelkv_page_compat(
    path: str | Path,
    *,
    allowed_dir: str | Path,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: int | None = None,
    max_decoded_bytes: int | None = None,
    **kwargs: Any,
) -> Any:
    """Load and verify a MongrelKV page in a single read (canonical mongrelkv supports scope_id=8/9)."""
    eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
    eff_max_decoded = resolve_max_decoded_bytes(max_decoded_bytes)
    extra = dict(kwargs)
    has_blob = _callable_accepts_kwarg(load_mongrelkv_page, "max_blob_bytes")
    has_dec = _callable_accepts_kwarg(load_mongrelkv_page, "max_decoded_bytes")
    if has_blob:
        extra["max_blob_bytes"] = eff_max_blob
    elif max_blob_bytes is not None or eff_max_blob != int(MAX_MONGREL_KV_BLOB_BYTES):
        raise MongrelKVCompatibilityError(
            "max_blob_bytes enforcement is unsupported by the installed load_mongrelkv_page; "
            "upgrade mongrelkv"
        )
    if has_dec:
        extra["max_decoded_bytes"] = eff_max_decoded
    elif max_decoded_bytes is not None or eff_max_decoded != int(MAX_DECODED_BYTES):
        raise MongrelKVCompatibilityError(
            "max_decoded_bytes enforcement is unsupported by the installed load_mongrelkv_page; "
            "upgrade mongrelkv"
        )
    loaded = load_mongrelkv_page(
        path,
        allowed_dir=allowed_dir,
        strict_bolt_geometry=strict_bolt_geometry,
        **extra,
    )
    dec_bytes = _page_decoded_fp32_bytes(loaded.page)
    if dec_bytes > eff_max_decoded:
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"MongrelKV decoded FP32 size {dec_bytes} exceeds {eff_max_decoded} bytes",
                _decoded_limit_override_hint(dec_bytes),
            )
        )
    return loaded


def prepare_mongrelkv_injection(
    options: MongrelKVRequestOptions,
    *,
    allowed_dir: str | Path | None,
    model: Any,
    model_key: Any,
    model_path: str | Path | None = None,
    effective_system_prompt: str | None = None,
    num_prompt_tokens: int | None = None,
    enable_thinking: bool = False,
    has_media: bool = False,
    is_completions: bool = False,
    hmac_key: bytes | str | None = None,
    current_unix_ts: int | None = None,
    page_cache: Any = None,
    strict_disk_reverify: bool | None = None,
    max_blob_bytes: int | None = None,
    max_decoded_bytes: int | None = None,
) -> PreparedMongrelKVInjection:
    """Load, cryptographically verify, and model-validate a MongrelKV request (fail-closed, zero CPU dequant)."""
    if not HAS_MONGRELKV:
        raise HTTPException(
            status_code=400,
            detail="MongrelKV requires 'mongrelkv' and 'mongrelkv-mlx' to be installed",
        )
    if allowed_dir is None or not str(allowed_dir).strip():
        raise HTTPException(
            status_code=400,
            detail="MongrelKV disk page loading is disabled; start rapid-mlx with --enable-mongrel-kv-dir",
        )
    if enable_thinking:
        raise HTTPException(
            status_code=400,
            detail="MongrelKV pages require enable_thinking=false",
        )
    if has_media:
        raise HTTPException(
            status_code=400,
            detail="MongrelKV page injection cannot be combined with multimodal media",
        )
    if model is None:
        raise HTTPException(
            status_code=400,
            detail="MongrelKV injection requires a loaded MLX language model",
        )

    eff_cache = page_cache if page_cache is not None else get_default_mongrelkv_page_cache()
    raw_blob: bytes | None = None
    raw_blob_loader: Callable[[], bytes] | None = None
    policy_digest = ""
    eff_max_blob: int | None = None
    eff_max_decoded: int | None = None
    try:
        eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
        eff_max_decoded = resolve_max_decoded_bytes(max_decoded_bytes)
        eff_strict = (
            strict_disk_reverify
            if strict_disk_reverify is not None
            else _parse_bool_env(
                ("MONGRELKV_STRICT_DISK_REVERIFY", "MLX_MONGRELKV_STRICT_DISK_REVERIFY"),
                False,
            )
        )
        if eff_cache is not None:
            lvs_kwargs: dict[str, Any] = {
                "tenant_id": options.tenant_id or "",
                "allowed_dir": allowed_dir,
                "expected_crc32": options.expected_crc32,
                "expected_sha256": options.expected_sha256,
                "expected_system_prompt_sha256": options.expected_system_prompt_sha256,
                "expected_base_fingerprint": options.expected_base_fingerprint,
                "expected_tokenizer_fingerprint": options.expected_tokenizer_fingerprint,
                "expected_adapter_fingerprint": options.expected_adapter_fingerprint,
                "hmac_key": hmac_key,
                "strict_bolt_geometry": options.strict_bolt_geometry,
                "current_unix_ts": current_unix_ts,
            }
            has_enforce_ts = _callable_accepts_kwarg(
                eff_cache.load_verified_summary, "enforce_manifest_validity_ts"
            )
            if has_enforce_ts:
                lvs_kwargs["enforce_manifest_validity_ts"] = (
                    int(time.time()) if current_unix_ts is None else None
                )
            has_strict_kw = _callable_accepts_kwarg(
                eff_cache.load_verified_summary, "strict_disk_reverify"
            )
            if has_strict_kw:
                lvs_kwargs["strict_disk_reverify"] = strict_disk_reverify
            elif eff_strict is True:
                raise MongrelKVCompatibilityError(
                    "strict_disk_reverify=True is unsupported by the active MongrelKVPageCache; "
                    "upgrade mongrelkv-mlx"
                )
            if _callable_accepts_kwarg(eff_cache.load_verified_summary, "hydrate_target"):
                dtype_name = _infer_model_dtype_name_pure(model)
                target_dtype_str = (
                    f"mlx.core.{dtype_name}" if HAS_MLX and mx is not None else dtype_name
                )
                lvs_kwargs["hydrate_target"] = (
                    model_key if model_key is not None else id(model),
                    target_dtype_str,
                    options.pos_offset,
                    0,
                    None,
                    None,
                    None,
                )
            has_lvs_blob = _callable_accepts_kwarg(
                eff_cache.load_verified_summary, "max_blob_bytes"
            )
            if has_lvs_blob:
                lvs_kwargs["max_blob_bytes"] = eff_max_blob
            elif max_blob_bytes is not None or eff_max_blob != int(
                MAX_MONGREL_KV_BLOB_BYTES
            ):
                raise MongrelKVCompatibilityError(
                    "max_blob_bytes enforcement is unsupported by the active MongrelKVPageCache; "
                    "upgrade mongrelkv-mlx"
                )
            has_lvs_decoded = _callable_accepts_kwarg(
                eff_cache.load_verified_summary, "max_decoded_bytes"
            )
            if has_lvs_decoded:
                lvs_kwargs["max_decoded_bytes"] = eff_max_decoded
            elif max_decoded_bytes is not None or eff_max_decoded != int(
                MAX_DECODED_BYTES
            ):
                raise MongrelKVCompatibilityError(
                    "max_decoded_bytes enforcement is unsupported by the active MongrelKVPageCache; "
                    "upgrade mongrelkv-mlx"
                )
            summary, raw_blob, policy_digest = eff_cache.load_verified_summary(
                options.page,
                **lvs_kwargs,
            )
            # Enforce [valid_from_ts, valid_to_ts] on older cache versions lacking enforce_manifest_validity_ts.
            if not has_enforce_ts and current_unix_ts is None and summary.manifest is not None:
                eff_cache._recheck_summary_constraints(
                    summary,
                    expected_crc32=options.expected_crc32,
                    expected_sha256=options.expected_sha256,
                    expected_system_prompt_sha256=options.expected_system_prompt_sha256,
                    expected_base_fingerprint=options.expected_base_fingerprint,
                    expected_tokenizer_fingerprint=options.expected_tokenizer_fingerprint,
                    expected_adapter_fingerprint=options.expected_adapter_fingerprint,
                    current_unix_ts=int(time.time()),
                )
            if int(summary.nbytes) > eff_max_blob:
                raise MongrelKVValidationError(
                    _format_ceiling_error(
                        f"MongrelKV blob length {summary.nbytes} exceeds {eff_max_blob} bytes",
                        _blob_limit_override_hint(int(summary.nbytes)),
                    )
                )
            dec_bytes = _page_decoded_fp32_bytes(summary.page_metadata)
            if dec_bytes > eff_max_decoded:
                raise MongrelKVValidationError(
                    _format_ceiling_error(
                        f"MongrelKV decoded FP32 size {dec_bytes} exceeds {eff_max_decoded} bytes",
                        _decoded_limit_override_hint(dec_bytes),
                    )
                )
            loaded = summary.to_loaded_page()
            if raw_blob is None:
                if _callable_accepts_kwarg(eff_cache.load_pinned_blob, "max_blob_bytes"):
                    raw_blob_loader = (
                        lambda _p=options.page, _s=summary, _d=allowed_dir, _c=eff_cache, _mb=eff_max_blob: _c.load_pinned_blob(
                            _p, _s, allowed_dir=_d, max_blob_bytes=_mb
                        )
                    )
                else:
                    raw_blob_loader = (
                        lambda _p=options.page, _s=summary, _d=allowed_dir, _c=eff_cache: _c.load_pinned_blob(
                            _p, _s, allowed_dir=_d
                        )
                    )
        else:
            loaded = _load_mongrelkv_page_compat(
                options.page,
                allowed_dir=allowed_dir,
                expected_crc32=options.expected_crc32,
                expected_sha256=options.expected_sha256,
                expected_system_prompt_sha256=options.expected_system_prompt_sha256,
                expected_base_fingerprint=options.expected_base_fingerprint,
                expected_tokenizer_fingerprint=options.expected_tokenizer_fingerprint,
                expected_adapter_fingerprint=options.expected_adapter_fingerprint,
                hmac_key=hmac_key,
                strict_bolt_geometry=options.strict_bolt_geometry,
                current_unix_ts=current_unix_ts,
                max_blob_bytes=eff_max_blob,
                max_decoded_bytes=eff_max_decoded,
            )
            if int(loaded.nbytes) > eff_max_blob:
                raise MongrelKVValidationError(
                    _format_ceiling_error(
                        f"MKKV blob length {loaded.nbytes} exceeds {eff_max_blob} bytes",
                        _blob_limit_override_hint(int(loaded.nbytes)),
                    )
                )
            if isinstance(loaded.page, MongrelKVPage):
                dec_bytes = _mkkv_page_decoded_fp32_bytes(loaded.page)
                if dec_bytes > eff_max_decoded:
                    raise MongrelKVValidationError(
                        _format_ceiling_error(
                            f"MKKV decoded FP32 size {dec_bytes} exceeds {eff_max_decoded} bytes",
                            _decoded_limit_override_hint(dec_bytes),
                        )
                    )
            if current_unix_ts is None and loaded.manifest is not None:
                recheck_man = dict(loaded.manifest)
                recheck_man["content_hash"] = ""
                recheck_man["checksum"] = ""
                verify_page_security(
                    b"",
                    loaded.page,
                    manifest=recheck_man,
                    precomputed_sha256=loaded.sha256,
                    precomputed_crc32=loaded.crc32,
                    current_unix_ts=int(time.time()),
                )
        if is_completions and (
            loaded.system_prompt_sha256 is not None
            or options.expected_system_prompt_sha256 is not None
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "MongrelKV pages binding system_prompt_sha256 cannot be used on "
                    "/v1/completions; use /v1/chat/completions or /v1/messages"
                ),
            )
        if (
            loaded.system_prompt_sha256 is not None
            or options.expected_system_prompt_sha256 is not None
        ):
            verify_effective_system_prompt(loaded, effective_system_prompt)
        verify_local_model_base_fingerprint(
            loaded,
            model_path,
            expected_base_fingerprint=options.expected_base_fingerprint,
        )
        captured_origin = _extract_captured_token_origin(loaded)
        validate_rapid_mongrelkv_compatibility(
            model,
            loaded,
            pos_offset=options.pos_offset,
            num_prompt_tokens=num_prompt_tokens,
        )
        _, cache_salt = compute_mongrelkv_cache_key(
            model_key=model_key,
            page_sha256=loaded.sha256,
            pos_offset=options.pos_offset,
            system_prompt_sha256=loaded.system_prompt_sha256,
            base_fingerprint=loaded.base_fingerprint,
            tenant_id=options.tenant_id,
        )
        pure_gqa = is_complete_pure_gqa_mongrelkv(model, loaded.page)
    except MongrelKVError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return PreparedMongrelKVInjection(
        loaded=loaded,
        pos_offset=options.pos_offset,
        captured_token_origin=captured_origin,
        cache_salt=cache_salt,
        page_ref=options.page,
        tenant_id=options.tenant_id,
        is_pure_gqa=pure_gqa,
        raw_blob=raw_blob,
        raw_blob_loader=raw_blob_loader,
        policy_digest=policy_digest,
        model_key=model_key,
        page_cache=eff_cache,
        max_blob_bytes=eff_max_blob,
        max_decoded_bytes=eff_max_decoded,
    )


def prepare_route_mongrel_kv_kwargs(
    request: Any,
    engine: Any,
    *,
    cfg: Any,
    model_key: str,
    messages: list[dict[str, Any]] | None = None,
    raw_messages: Sequence[Any] | None = None,
    anthropic_system: Any = None,
    num_prompt_tokens: int | None = None,
    enable_thinking: bool | None = False,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    thinking_type: str | None = None,
    reasoning_effort: str | None = None,
    reasoning_max_tokens: int | None = None,
    has_media: bool = False,
    for_chat: bool = False,
    is_completions: bool = False,
) -> dict[str, Any]:
    """Route-level helper returning ``{}`` with zero overhead when MongrelKV is unset."""
    if not has_mongrel_kv_fields(request):
        return {}
    opts = normalize_mongrel_kv_request(
        getattr(request, "mongrel_kv", None),
        getattr(request, "mongrel_kv_page", None),
        getattr(request, "mongrel_kv_pos_offset", None),
    )
    if opts is None:
        return {}
    _check_runtime_compatibility(engine)
    enforce_mongrel_kv_thinking_disabled(
        request,
        enable_thinking=enable_thinking,
        chat_template_kwargs=chat_template_kwargs,
        thinking_type=thinking_type,
        reasoning_effort=reasoning_effort,
        reasoning_max_tokens=reasoning_max_tokens,
    )
    effective_has_media = bool(
        has_media
        or messages_contain_multimodal_media(raw_messages)
        or messages_contain_multimodal_media(messages)
    )
    if anthropic_system is None and raw_messages is not None:
        validate_chat_system_messages(raw_messages)
    effective_system_prompt: str | None = None
    if anthropic_system is not None:
        effective_system_prompt = extract_anthropic_system_prompt(anthropic_system)
    elif messages is not None:
        effective_system_prompt = extract_effective_chat_system_prompt(messages)
    model_path = (
        getattr(cfg, "model_path", None)
        or getattr(engine, "model_name", None)
        or getattr(engine, "_model_name", None)
    )
    prepared = prepare_mongrelkv_injection(
        opts,
        allowed_dir=getattr(cfg, "mongrel_kv_dir", None),
        model=resolve_engine_mlx_model(engine),
        model_key=model_key,
        model_path=model_path,
        effective_system_prompt=effective_system_prompt,
        num_prompt_tokens=num_prompt_tokens,
        enable_thinking=False,
        has_media=effective_has_media,
        is_completions=is_completions,
        hmac_key=getattr(cfg, "mongrel_kv_hmac_key", None),
    )
    result: dict[str, Any] = {"mongrel_kv": prepared, "cache_persist": False}
    if for_chat:
        result["enable_thinking"] = False
    return result


def _eval_cache_arrays(prompt_cache: list[Any]) -> None:
    arrays: list[mx.array] = []
    for entry in prompt_cache:
        sub = getattr(entry, "caches", None)
        if isinstance(sub, (list, tuple)):
            _eval_cache_arrays(list(sub))
            continue
        state = getattr(entry, "state", None)
        if isinstance(state, (list, tuple)):
            for item in state:
                if isinstance(item, mx.array):
                    arrays.append(item)
    if arrays:
        mx.eval(*arrays)


def hydrate_rapid_prompt_cache(
    model: Any,
    prompt_token_ids: Sequence[int],
    prepared: PreparedMongrelKVInjection,
    *,
    prompt_cache: list[Any] | None = None,
    page_cache: Any = None,
) -> tuple[list[Any], list[int], int, MongrelKVHydrationResult]:
    """Hydrate a verified MongrelKV injection using canonical ``mongrelkv-mlx`` (GPU dequant, bounded MLX cache, pure-GQA partial overlap)."""
    tokens = list(prompt_token_ids)
    page = prepared.page
    pos_offset = prepared.pos_offset
    captured_origin = prepared.captured_token_origin

    if pos_offset >= len(tokens):
        raise MongrelKVCompatibilityError(
            f"pos_offset ({pos_offset}) must be strictly less than prompt length ({len(tokens)})"
        )

    eff_cache = page_cache if page_cache is not None else prepared.page_cache
    eff_max_blob = resolve_max_blob_bytes(prepared.max_blob_bytes)
    eff_max_decoded = resolve_max_decoded_bytes(prepared.max_decoded_bytes)
    cap_kwargs: dict[str, Any] = {}
    if _callable_accepts_kwarg(prepare_and_hydrate_prompt_cache, "max_blob_bytes"):
        cap_kwargs["max_blob_bytes"] = eff_max_blob
    if _callable_accepts_kwarg(prepare_and_hydrate_prompt_cache, "max_decoded_bytes"):
        cap_kwargs["max_decoded_bytes"] = eff_max_decoded

    if isinstance(page, MongrelKVPage):
        if pos_offset > 0 and page.has_local_layers:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset is unsupported for MKKV scopes containing local SWA layers"
            )
        delta_pos = pos_offset - captured_origin
        if delta_pos != 0:
            for layer in page.layers:
                if not layer.is_global:
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {layer.layer_id} is marked non-global; "
                        f"non-zero RoPE delta ({delta_pos}) is unsupported"
                    )
            # Perform a single exact FP64 rotation using Rapid-MLX's flat+nested
            # rope_parameters/rope_scaling resolver, then pass captured_token_origin=pos_offset
            # and rope_dim=0 so prepare_and_hydrate_prompt_cache prefills tokens[existing:pos_offset]
            # and appends/slice-injects K/V without a second rotation or dropping flat rope_scaling.
            src_page = page
            if not getattr(page, "has_decoded_tensors", True) and (
                not page.layers or getattr(page.layers[0], "k_data", None) is None
            ):
                blob = prepared.raw_blob
                if blob is None and prepared.raw_blob_loader is not None:
                    blob = prepared.raw_blob_loader()
                if blob is None:
                    raise MongrelKVCompatibilityError(
                        "Metadata-only MKKV page cannot be rebased without raw bytes"
                    )
                parse_extra: dict[str, Any] = {}
                if _callable_accepts_kwarg(parse_mongrelkv_page, "max_blob_bytes"):
                    parse_extra["max_blob_bytes"] = eff_max_blob
                if _callable_accepts_kwarg(parse_mongrelkv_page, "max_decoded_bytes"):
                    parse_extra["max_decoded_bytes"] = eff_max_decoded
                src_page = parse_mongrelkv_page(
                    blob, decode_tensors=False, validate_numeric=False, **parse_extra
                )
            page_for_hydrate = _rebase_mkkv_page_for_delta(
                model, src_page, delta_pos=delta_pos
            )
            hydrate_arg: Any = page_for_hydrate
            if isinstance(prepared.loaded, LoadedMongrelKVPage):
                rebased_manifest = (
                    dict(prepared.loaded.manifest)
                    if isinstance(prepared.loaded.manifest, Mapping)
                    else None
                )
                if rebased_manifest is not None:
                    rebased_manifest["captured_token_origin"] = pos_offset
                hydrate_arg = LoadedMongrelKVPage(
                    page=page_for_hydrate,
                    sha256=prepared.loaded.sha256,
                    crc32=prepared.loaded.crc32,
                    nbytes=prepared.loaded.nbytes,
                    manifest=rebased_manifest,
                    source_path=prepared.loaded.source_path,
                )
            cache, remaining, result = prepare_and_hydrate_prompt_cache(
                model,
                tokens,
                hydrate_arg,
                pos_offset=pos_offset,
                captured_token_origin=pos_offset,
                rope_dim=0,
                prompt_cache=prompt_cache,
                **cap_kwargs,
            )
            result.extra_metadata["delta_pos"] = delta_pos
        else:
            page_arg = (
                prepared.loaded
                if isinstance(prepared.loaded, LoadedMongrelKVPage)
                else page
            )
            cache, remaining, result = prepare_and_hydrate_prompt_cache(
                model,
                tokens,
                page_arg,
                pos_offset=pos_offset,
                captured_token_origin=captured_origin,
                rope_dim=0,
                prompt_cache=prompt_cache,
                page_cache=eff_cache,
                raw_blob=prepared.raw_blob,
                raw_blob_loader=prepared.raw_blob_loader,
                tenant_id=prepared.tenant_id or "",
                policy_digest=prepared.policy_digest,
                model_key=prepared.model_key,
                **cap_kwargs,
            )

        # Clear untouched SWA RotatingKVCache layers whose prefilled prefix
        # tokens [0..pos_offset) have expired strictly beyond the sliding window
        # after injecting page.n_tokens of document KV.
        if pos_offset > 0:
            for lid in result.untouched_swa_layers:
                layer_cache = cache[lid]
                max_size = getattr(layer_cache, "max_size", None)
                if (
                    _is_rotating_kv_cache(layer_cache)
                    and max_size is not None
                    and page.n_tokens >= int(max_size)
                ):
                    layer_cache.keys = None
                    layer_cache.values = None
                    layer_cache.offset = 0
                    if hasattr(layer_cache, "_idx"):
                        layer_cache._idx = 0

        existing_off = (
            int(cache[page.layers[0].layer_id].offset)
            if page.layers and hasattr(cache[page.layers[0].layer_id], "offset")
            else pos_offset + page.n_tokens
        )
        cached_tokens = max(existing_off, pos_offset + page.n_tokens)
    else:
        if captured_origin != 0:
            raise MongrelKVCompatibilityError(
                "Hybrid MHSP/CHSP manifests require captured_token_origin to be unset or 0"
            )
        page_arg = (
            prepared.loaded
            if isinstance(prepared.loaded, LoadedMongrelKVPage)
            else page
        )
        cache, remaining, result = prepare_and_hydrate_prompt_cache(
            model,
            tokens,
            page_arg,
            pos_offset=0,
            prompt_cache=prompt_cache,
            page_cache=eff_cache,
            raw_blob=prepared.raw_blob,
            raw_blob_loader=prepared.raw_blob_loader,
            tenant_id=prepared.tenant_id or "",
            policy_digest=prepared.policy_digest,
            model_key=prepared.model_key,
            **cap_kwargs,
        )
        cached_tokens = int(result.n_tokens)

    # F7: No trailing redundant _eval_cache_arrays(cache) - mongrelkv-mlx already
    # materializes and verifies finiteness in a single batched sync.
    return cache, list(remaining), cached_tokens, result


def _stage_kv_entry_f32(entry: Any, layer_id: int) -> tuple[mx.array, mx.array]:
    if not _is_any_kv_cache(entry):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_id} expected KVCache for extraction, got {type(entry).__name__}"
        )
    if entry.keys is None or entry.values is None or entry.offset <= 0:
        raise MongrelKVCompatibilityError(
            f"Layer {layer_id} KVCache is empty (offset={entry.offset})"
        )
    n_tok = int(entry.offset)
    if _is_rotating_kv_cache(entry) and n_tok > int(entry.max_size):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_id} RotatingKVCache has wrapped (offset={n_tok} > max_size={entry.max_size})"
        )
    k_slice = entry.keys[:, :, :n_tok, :].astype(mx.float32)
    v_slice = entry.values[:, :, :n_tok, :].astype(mx.float32)
    return k_slice, v_slice


def _finalize_kv_entry_thd_f32(
    k_slice: mx.array, v_slice: mx.array, layer_id: int
) -> tuple[np.ndarray, np.ndarray]:
    k_np = np.asarray(k_slice, dtype=np.float32)
    v_np = np.asarray(v_slice, dtype=np.float32)
    if k_np.ndim != 4 or k_np.shape[0] != 1 or k_np.shape != v_np.shape:
        raise MongrelKVCompatibilityError(
            f"Layer {layer_id} K/V cache shape {k_np.shape} invalid for batch-1 extraction"
        )
    k_thd = np.ascontiguousarray(np.transpose(k_np[0], (1, 0, 2)), dtype=np.float32)
    v_thd = np.ascontiguousarray(np.transpose(v_np[0], (1, 0, 2)), dtype=np.float32)
    _check_finite_numpy(k_thd)
    _check_finite_numpy(v_thd)
    return k_thd, v_thd


def _extract_kv_entry_thd_f32(entry: Any, layer_id: int) -> tuple[np.ndarray, np.ndarray]:
    k_slice, v_slice = _stage_kv_entry_f32(entry, layer_id)
    mx.eval(k_slice, v_slice)
    return _finalize_kv_entry_thd_f32(k_slice, v_slice, layer_id)


def _resolve_ple_eos_token_id(model: Any) -> int:
    raw_args = getattr(model, "args", None)
    for obj in (
        raw_args,
        getattr(raw_args, "text", None),
        getattr(raw_args, "text_config", None),
    ):
        if obj is None:
            continue
        val = (
            obj.get("eos_token_id")
            if isinstance(obj, Mapping)
            else getattr(obj, "eos_token_id", None)
        )
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, list) and val and isinstance(val[0], int):
            return val[0]
    return 0


def extract_rapid_mkkv_page(
    model: Any,
    prompt_cache: Sequence[Any],
    *,
    version: int = 2,
    scope: str | None = None,
    quant: Any = None,
    last_layer_q8: bool = True,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: int | None = None,
    max_decoded_bytes: int | None = None,
) -> bytes:
    """Extract a populated MLX prompt cache into canonical `.mkkv` v1/v2 wire bytes."""
    if not HAS_MONGRELKV:
        raise MongrelKVCompatibilityError("mongrelkv package is required for extraction")
    eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
    eff_max_decoded = resolve_max_decoded_bytes(max_decoded_bytes)
    caps = describe_rapid_mongrelkv_capabilities(model)
    if not caps.supports_mkkv:
        raise MongrelKVCompatibilityError(
            f"Model arch {caps.arch_family!r} does not support MKKV extraction"
        )
    eff_scope = scope or caps.supported_mkkv_scopes[0]
    is_mla = eff_scope == GENERIC_MLA_SCOPE
    if is_mla:
        target_lids = caps.mla_layers
        if not (1 <= len(target_lids) <= MAX_GENERIC_GLOBAL_LAYERS):
            raise MongrelKVCompatibilityError(
                f"Model MLA layer count {len(target_lids)} invalid for generic_mla"
            )
    elif eff_scope == GENERIC_GLOBAL_SCOPE:
        if caps.mla_layers:
            raise MongrelKVCompatibilityError(
                "MLA models must extract with scope='generic_mla', not 'generic_global'"
            )
        target_lids = caps.global_layers
        if not (1 <= len(target_lids) <= MAX_GENERIC_GLOBAL_LAYERS):
            raise MongrelKVCompatibilityError(
                f"Model global layer count {len(target_lids)} invalid for generic_global"
            )
    elif eff_scope in SCOPE_LAYERS:
        if caps.mla_layers:
            raise MongrelKVCompatibilityError(
                f"MLA models must extract with scope='generic_mla', not {eff_scope!r}"
            )
        target_lids = SCOPE_LAYERS[eff_scope]
    else:
        raise MongrelKVCompatibilityError(f"Unknown MKKV scope {eff_scope!r}")
    eff_quant = KvQuantKind.INT4_G32 if quant is None else (
        quant if isinstance(quant, KvQuantKind) else KvQuantKind.from_str(str(quant))
    )
    if not is_mla and eff_quant in (
        KvQuantKind.MLA_INT4_G32_FWHT,
        KvQuantKind.MLA_INT4_G32_FWHT_B512,
    ):
        raise MongrelKVCompatibilityError(
            f"MLA quant {eff_quant.label!r} is unsupported on non-MLA scope {eff_scope!r}"
        )
    if is_mla and eff_quant in (
        KvQuantKind.K_INT8_V_INT4_G32_FWHT,
        KvQuantKind.K_INT4_V_INT4_G32_FWHT,
    ):
        raise MongrelKVCompatibilityError(
            f"Non-MLA FWHT quant {eff_quant.label!r} is unsupported on scope 'generic_mla'"
        )

    layers_kv: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
    n_tokens: int | None = None
    n_kv_heads: int | None = None
    if is_mla:
        model_layers = _resolve_model_layers(model)
        assert model_layers is not None
        staged_mla: list[tuple[int, mx.array, mx.array | None, int, int]] = []
        eval_list: list[mx.array] = []
        for lid in target_lids:
            if lid >= len(prompt_cache):
                raise MongrelKVCompatibilityError(
                    f"Scope {eff_scope!r} layer {lid} out of range for cache length {len(prompt_cache)}"
                )
            entry = prompt_cache[lid]
            if not _is_plain_kv_cache(entry):
                raise MongrelKVCompatibilityError(
                    f"MLA layer {lid} expected KVCache for extraction, got {type(entry).__name__}"
                )
            if entry.keys is None or entry.offset <= 0:
                raise MongrelKVCompatibilityError(
                    f"MLA layer {lid} KVCache is empty (offset={entry.offset})"
                )
            kv_lora_rank, qk_rope_head_dim = _get_mla_layer_dims(
                getattr(model_layers[lid], "self_attn", None)
            )
            if eff_quant == KvQuantKind.MLA_INT4_G32_FWHT_B512 and (
                kv_lora_rank != MLA_B512_ROT_DIM
                or qk_rope_head_dim != (MLA_B512_HEAD_DIM - MLA_B512_ROT_DIM)
            ):
                raise MongrelKVCompatibilityError(
                    f"MLA layer {lid} quant mla_int4_g32_fwht_b512 requires exact "
                    f"(kv_lora_rank=512, qk_rope_head_dim=64), got ({kv_lora_rank}, {qk_rope_head_dim})"
                )
            n_tok = int(entry.offset)
            c_kv_sl = entry.keys[:, :, :n_tok, :].astype(mx.float32)
            eval_list.append(c_kv_sl)
            k_pe_sl: mx.array | None = None
            if qk_rope_head_dim > 0:
                if entry.values is None:
                    raise MongrelKVCompatibilityError(
                        f"MLA layer {lid} KVCache values (k_pe) is empty"
                    )
                k_pe_sl = entry.values[:, :, :n_tok, :].astype(mx.float32)
                eval_list.append(k_pe_sl)
            staged_mla.append((lid, c_kv_sl, k_pe_sl, kv_lora_rank, qk_rope_head_dim))
        if eval_list:
            mx.eval(*eval_list)

        for lid, c_kv_sl, k_pe_sl, kv_lora_rank, qk_rope_head_dim in staged_mla:
            c_np = np.asarray(c_kv_sl, dtype=np.float32)
            if (
                c_np.ndim != 4
                or c_np.shape[0] != 1
                or c_np.shape[1] != 1
                or c_np.shape[3] != kv_lora_rank
            ):
                raise MongrelKVCompatibilityError(
                    f"MLA layer {lid} c_kv shape {c_np.shape} != (1, 1, T, {kv_lora_rank})"
                )
            c_thd = np.ascontiguousarray(
                np.transpose(c_np[0], (1, 0, 2)), dtype=np.float32
            )
            _check_finite_numpy(c_thd)
            if qk_rope_head_dim > 0:
                assert k_pe_sl is not None
                p_np = np.asarray(k_pe_sl, dtype=np.float32)
                if (
                    p_np.ndim != 4
                    or p_np.shape[0] != 1
                    or p_np.shape[1] != 1
                    or p_np.shape[2] != c_np.shape[2]
                    or p_np.shape[3] != qk_rope_head_dim
                ):
                    raise MongrelKVCompatibilityError(
                        f"MLA layer {lid} k_pe shape {p_np.shape} != "
                        f"(1, 1, {c_np.shape[2]}, {qk_rope_head_dim})"
                    )
                p_thd = np.ascontiguousarray(
                    np.transpose(p_np[0], (1, 0, 2)), dtype=np.float32
                )
                _check_finite_numpy(p_thd)
                mla_thd = np.ascontiguousarray(
                    np.concatenate([c_thd, p_thd], axis=-1), dtype=np.float32
                )
            else:
                mla_thd = c_thd
            t_cur = int(mla_thd.shape[0])
            if n_tokens is None:
                n_tokens = t_cur
            elif t_cur != n_tokens:
                raise MongrelKVCompatibilityError(
                    f"MLA layer {lid} n_tokens={t_cur} disagrees with {n_tokens}"
                )
            layers_kv[lid] = (mla_thd, None)
        n_kv_heads = 1
    else:
        # Batch mx.eval to 1 call across all target layers (I3).
        staged_pairs: list[tuple[int, mx.array, mx.array]] = []
        eval_list = []
        for lid in target_lids:
            if lid >= len(prompt_cache):
                raise MongrelKVCompatibilityError(
                    f"Scope {eff_scope!r} layer {lid} out of range for cache length {len(prompt_cache)}"
                )
            k_s, v_s = _stage_kv_entry_f32(prompt_cache[lid], lid)
            staged_pairs.append((lid, k_s, v_s))
            eval_list.extend((k_s, v_s))
        if eval_list:
            mx.eval(*eval_list)

        for lid, k_s, v_s in staged_pairs:
            k_thd, v_thd = _finalize_kv_entry_thd_f32(k_s, v_s, lid)
            t_cur, h_cur, _ = k_thd.shape
            if n_tokens is None:
                n_tokens, n_kv_heads = int(t_cur), int(h_cur)
            elif t_cur != n_tokens or h_cur != n_kv_heads:
                raise MongrelKVCompatibilityError(
                    f"Layer {lid} shape {(t_cur, h_cur)} disagrees with {(n_tokens, n_kv_heads)}"
                )
            layers_kv[lid] = (k_thd, v_thd)

    assert n_tokens is not None and n_kv_heads is not None
    if eff_scope == GENERIC_GLOBAL_SCOPE:
        layer_quants = {lid: eff_quant for lid in target_lids}
        if version == 2 and last_layer_q8 and target_lids:
            layer_quants[target_lids[-1]] = KvQuantKind.INT8_G32
        return _encode_mkkv_scope8_compat(
            version=version,
            n_tokens=n_tokens,
            n_kv_heads=n_kv_heads,
            layers_kv=layers_kv,  # type: ignore[arg-type]
            quant=eff_quant,
            layer_quants=layer_quants,
            strict_bolt_geometry=strict_bolt_geometry,
            max_blob_bytes=eff_max_blob,
            max_decoded_bytes=eff_max_decoded,
        )
    if version == 1:
        _precheck_encode_mkkv_caps(
            version=1,
            scope=eff_scope,
            n_tokens=n_tokens,
            n_kv_heads=n_kv_heads,
            layers_kv=layers_kv,
            layer_quants={lid: eff_quant for lid in target_lids},
            eff_max_blob=eff_max_blob,
            eff_max_decoded=eff_max_decoded,
        )
        extra_v1: dict[str, Any] = {}
        if _callable_accepts_kwarg(encode_mkkv_v1, "max_blob_bytes"):
            extra_v1["max_blob_bytes"] = eff_max_blob
        if _callable_accepts_kwarg(encode_mkkv_v1, "max_decoded_bytes"):
            extra_v1["max_decoded_bytes"] = eff_max_decoded
        out_v1 = encode_mkkv_v1(
            scope=eff_scope,
            quant=eff_quant,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=strict_bolt_geometry,
            **extra_v1,
        )
        if len(out_v1) > eff_max_blob:
            raise MongrelKVValidationError(
                _format_ceiling_error(
                    f"MKKV wire blob size {len(out_v1)} exceeds {eff_max_blob} bytes",
                    _blob_limit_override_hint(len(out_v1)),
                )
            )
        return out_v1
    if version == 2:
        layer_quants = {lid: eff_quant for lid in target_lids}
        if last_layer_q8 and target_lids:
            layer_quants[target_lids[-1]] = KvQuantKind.INT8_G32
        _precheck_encode_mkkv_caps(
            version=2,
            scope=eff_scope,
            n_tokens=n_tokens,
            n_kv_heads=n_kv_heads,
            layers_kv=layers_kv,
            layer_quants=layer_quants,
            eff_max_blob=eff_max_blob,
            eff_max_decoded=eff_max_decoded,
        )
        extra_v2: dict[str, Any] = {}
        if _callable_accepts_kwarg(encode_mkkv_v2, "max_blob_bytes"):
            extra_v2["max_blob_bytes"] = eff_max_blob
        if _callable_accepts_kwarg(encode_mkkv_v2, "max_decoded_bytes"):
            extra_v2["max_decoded_bytes"] = eff_max_decoded
        out_v2 = encode_mkkv_v2(
            scope=eff_scope,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            layer_quants=layer_quants,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=strict_bolt_geometry,
            **extra_v2,
        )
        if len(out_v2) > eff_max_blob:
            raise MongrelKVValidationError(
                _format_ceiling_error(
                    f"MKKV wire blob size {len(out_v2)} exceeds {eff_max_blob} bytes",
                    _blob_limit_override_hint(len(out_v2)),
                )
            )
        return out_v2
    raise MongrelKVValidationError(f"Unsupported MKKV version {version}")


def extract_rapid_mhsp_page(
    model: Any,
    prompt_cache: Sequence[Any],
    tok_hist: Sequence[int],
    *,
    recurrent_quant: Any = None,
    kv_type: Any = None,
    model_fingerprint: bytes = b"\x00" * 32,
    tokenizer_fingerprint: bytes = b"\x00" * 32,
    adapter_fingerprint: bytes = b"\x00" * 32,
    prefix_token_sha256: bytes | None = None,
    tmax: int | None = None,
    last_h_nextn: np.ndarray | None = None,
) -> bytes:
    """Extract a populated Qwen4 MLX cache into canonical `MHSP` v1/v2 (`rec8`) bytes."""
    if not HAS_MONGRELKV:
        raise MongrelKVCompatibilityError("mongrelkv package is required for extraction")
    caps = describe_rapid_mongrelkv_capabilities(model)
    if not caps.supports_mhsp:
        raise MongrelKVCompatibilityError(
            f"Model arch {caps.arch_family!r} does not support MHSP extraction"
        )
    model_layers = _resolve_model_layers(model)
    assert model_layers is not None
    n_layers = len(model_layers)
    if len(prompt_cache) != n_layers:
        raise MongrelKVCompatibilityError(
            f"Cache length {len(prompt_cache)} != model layers {n_layers}"
        )
    tok_arr = np.asarray(list(tok_hist), dtype=np.int32)
    if tok_arr.ndim != 1 or tok_arr.size == 0:
        raise MongrelKVCompatibilityError("MHSP extraction requires non-empty 1D tok_hist")
    n_pos = int(tok_arr.size)
    computed_prefix_sha = hashlib.sha256(tok_arr.astype("<i4").tobytes()).digest()
    if prefix_token_sha256 is None:
        eff_prefix_sha = computed_prefix_sha
    else:
        if bytes(prefix_token_sha256) != computed_prefix_sha:
            raise MongrelKVValidationError(
                "Explicit prefix_token_sha256 does not match SHA-256(le32(tok_hist))"
            )
        eff_prefix_sha = bytes(prefix_token_sha256)

    def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
        if obj is None:
            return default
        if isinstance(obj, Mapping):
            return obj.get(key, default)
        return getattr(obj, key, default)

    raw_args = getattr(model, "args", None)
    text_args = (
        _cfg_get(raw_args, "text")
        or _cfg_get(raw_args, "text_config")
        or raw_args
    )
    hidden = int(_cfg_get(text_args, "hidden_size"))
    vocab = int(_cfg_get(text_args, "vocab_size"))
    if int(np.min(tok_arr)) < 0 or int(np.max(tok_arr)) >= vocab:
        raise MongrelKVCompatibilityError("tok_hist contains out-of-range token IDs")
    hc = int(_cfg_get(text_args, "hc_count", 1))
    ple_conv_k = int(_cfg_get(text_args, "ple_conv_kernel_size", 3))
    ple_ngram = int(_cfg_get(text_args, "ngram_size", 3))
    ple_index = caps.ple_layer_index if caps.ple_layer_index is not None else 0

    first_qsa = model_layers[caps.global_layers[0]].self_attn
    n_kv_heads = int(first_qsa.n_kv_heads)
    head_dim = int(first_qsa.head_dim)
    idx_mod = getattr(first_qsa, "indexer", None)
    idx_hd = int(idx_mod.head_dim) if idx_mod is not None else 0
    idx_kpool = int(idx_mod.compress_ratio) if idx_mod is not None else 1

    first_gdn = model_layers[caps.gdn_layers[0]].linear_attn
    gdn_nk = int(first_gdn.n_k)
    gdn_nv = int(first_gdn.n_v)
    gdn_dk = int(first_gdn.dk)
    gdn_dv = int(first_gdn.dv)
    gdn_dconv = int(first_gdn.conv_kernel_size)

    eff_rquant = HybridRecurrentQuant.INT8_G32 if recurrent_quant is None else recurrent_quant
    eff_kv_type = Qwen4KvType.F16 if kv_type is None else kv_type
    ple_eos = _resolve_ple_eos_token_id(model)

    # Stage all layer slices lazily and run 1 batched mx.eval across the whole model (I3).
    pending_qsa: dict[int, tuple[mx.array, mx.array, mx.array | None, mx.array | None]] = {}
    pending_gdn: dict[int, tuple[mx.array, mx.array, mx.array | None, mx.array | None]] = {}
    eval_list: list[mx.array] = []
    for lid in range(n_layers):
        entry = prompt_cache[lid]
        if lid in caps.global_layers:
            if _is_cache_list(entry):
                kv_c, idx_c = entry[0], entry[1]
            else:
                kv_c, idx_c = entry, None
            k_s, v_s = _stage_kv_entry_f32(kv_c, lid)
            eval_list.extend((k_s, v_s))
            raw_k_mx = None
            blk_v_mx = None
            if idx_c is not None and idx_hd > 0:
                if idx_c.keys is None or idx_c.values is None or int(idx_c.offset) != n_pos:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} indexer cache offset {getattr(idx_c, 'offset', None)} != n_pos ({n_pos})"
                    )
                raw_k_mx = idx_c.keys[0, 0, :n_pos, :].astype(mx.float32)
                blk_v_mx = idx_c.values[0, 0, :n_pos, :].astype(mx.float32)
                eval_list.extend((raw_k_mx, blk_v_mx))
            pending_qsa[lid] = (k_s, v_s, raw_k_mx, blk_v_mx)
        else:
            if not _is_arrays_cache(entry) or len(entry.cache) < 2:
                raise MongrelKVCompatibilityError(
                    f"MHSP GDN layer {lid} requires populated ArraysCache(size>=2)"
                )
            if entry[0] is None or entry[1] is None:
                raise MongrelKVCompatibilityError(f"MHSP GDN layer {lid} cache is empty")
            conv_mx = entry[0][0].astype(mx.float32)
            state_mx = entry[1][0].astype(mx.float32)
            eval_list.extend((conv_mx, state_mx))
            ple_mx = None
            ple_tok_mx = None
            if lid == ple_index and len(entry.cache) >= 4:
                if entry[2] is None:
                    raise MongrelKVCompatibilityError(f"MHSP PLE layer {lid} conv state missing")
                ple_mx = entry[2][0].astype(mx.float32)
                eval_list.append(ple_mx)
                if entry[3] is not None and ple_ngram > 1:
                    ple_tok_mx = entry[3]
                    eval_list.append(ple_tok_mx)
            pending_gdn[lid] = (conv_mx, state_mx, ple_mx, ple_tok_mx)
    if eval_list:
        mx.eval(*eval_list)

    layer_states: list[Any] = []
    ple_conv_arr: np.ndarray | None = None
    for lid in range(n_layers):
        if lid in pending_qsa:
            k_s, v_s, raw_k_mx, blk_v_mx = pending_qsa[lid]
            k_thd, v_thd = _finalize_kv_entry_thd_f32(k_s, v_s, lid)
            if k_thd.shape != (n_pos, n_kv_heads, head_dim):
                raise MongrelKVCompatibilityError(
                    f"MHSP QSA layer {lid} KV shape {k_thd.shape} != {(n_pos, n_kv_heads, head_dim)}"
                )
            k_bytes = encode_hybrid_kv_tensor(k_thd, eff_kv_type)
            v_bytes = encode_hybrid_kv_tensor(v_thd, eff_kv_type)
            presence = MHSP_PRESENCE_KV
            indexer_state = None
            pool_stride = max(1, idx_kpool)
            n_pool = n_pos // pool_stride
            if raw_k_mx is not None and blk_v_mx is not None:
                raw_k = np.asarray(raw_k_mx, dtype=np.float32)
                blk_v = np.asarray(blk_v_mx, dtype=np.float32)
                _check_finite_numpy(raw_k)
                _check_finite_numpy(blk_v)
                ring = np.zeros((MHSP_INDEXER_RING_ENTRIES, idx_hd), dtype=np.float32)
                ring_start = max(0, n_pos - MHSP_INDEXER_RING_ENTRIES)
                if n_pos > ring_start:
                    ring_idx = np.arange(ring_start, n_pos) & (
                        MHSP_INDEXER_RING_ENTRIES - 1
                    )
                    ring[ring_idx] = raw_k[ring_start:n_pos]
                if n_pool > 0:
                    pooled = np.ascontiguousarray(
                        blk_v[pool_stride - 1 : n_pool * pool_stride : pool_stride],
                        dtype=np.float32,
                    )
                else:
                    pooled = np.zeros((0, idx_hd), dtype=np.float32)
                indexer_state = Qwen4IndexerState(ring=ring, pooled_keys=pooled)
                presence |= MHSP_PRESENCE_INDEXER
            layer_states.append(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=lid,
                        layer_type=MHSP_LAYER_TYPE_QSA,
                        presence=presence,
                        pool_stride=pool_stride,
                        n_pool=n_pool,
                    ),
                    k_bytes=k_bytes,
                    v_bytes=v_bytes,
                    indexer=indexer_state,
                )
            )
        else:
            conv_mx, state_mx, ple_mx, ple_tok_mx = pending_gdn[lid]
            conv_np = np.ascontiguousarray(np.asarray(conv_mx, dtype=np.float32))
            state_np = np.ascontiguousarray(np.asarray(state_mx, dtype=np.float32))
            _check_finite_numpy(conv_np)
            _check_finite_numpy(state_np)
            if ple_mx is not None:
                ple_conv_arr = np.ascontiguousarray(
                    np.asarray(ple_mx, dtype=np.float32).reshape(
                        ple_conv_k - 1, ple_ngram, hc, hidden
                    )
                )
                _check_finite_numpy(ple_conv_arr)
                if ple_tok_mx is not None and ple_ngram > 1:
                    cached_prev = [int(x) ^ int(ple_eos) for x in np.asarray(ple_tok_mx[0]).tolist()]
                    need = ple_ngram - 1
                    exp_tail = tok_arr[-need:].tolist()
                    if len(exp_tail) < need:
                        exp_tail = [ple_eos] * (need - len(exp_tail)) + exp_tail
                    if cached_prev != exp_tail:
                        raise MongrelKVCompatibilityError(
                            f"MHSP PLE cached token tail {cached_prev} disagrees with tok_hist tail {exp_tail}"
                        )
            pool_stride = max(1, idx_kpool)
            layer_states.append(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=lid,
                        layer_type=MHSP_LAYER_TYPE_GDN,
                        presence=MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV,
                        pool_stride=pool_stride,
                        n_pool=n_pos // pool_stride,
                    ),
                    gdn=Qwen4GdnState(conv_state=conv_np, state=state_np),
                )
            )

    if ple_conv_arr is None:
        ple_conv_arr = np.zeros((ple_conv_k - 1, ple_ngram, hc, hidden), dtype=np.float32)
    nextn_arr = (
        np.zeros((hc, hidden), dtype=np.float32)
        if last_h_nextn is None
        else np.ascontiguousarray(last_h_nextn, dtype=np.float32).reshape(hc, hidden)
    )
    _check_finite_numpy(nextn_arr)

    version = (
        HYBRID_STATE_PAGE_VERSION_V1
        if eff_rquant == HybridRecurrentQuant.FP32
        else HYBRID_STATE_PAGE_VERSION_V2
    )
    flags = 0
    if eff_rquant == HybridRecurrentQuant.INT8_G32:
        flags = HYBRID_FLAG_RECURRENT_QUANT_INT8_G32
    elif eff_rquant == HybridRecurrentQuant.BF16:
        flags = HYBRID_FLAG_RECURRENT_QUANT_BF16

    env = HybridEnvelope(
        magic=MHSP_MAGIC,
        version=version,
        flags=flags,
        header_bytes=HYBRID_ENVELOPE_BYTES + 76 + len(layer_states) * 16,
        payload_bytes=0,
        n_pos=n_pos,
        tmax=max(n_pos, int(tmax)) if tmax is not None else n_pos,
        model_fingerprint=model_fingerprint,
        tokenizer_fingerprint=tokenizer_fingerprint,
        adapter_fingerprint=adapter_fingerprint,
        prefix_token_sha256=eff_prefix_sha,
    )
    hdr = Qwen4Header(
        hidden=hidden,
        n_layers=n_layers,
        n_qsa=len(caps.global_layers),
        n_gdn=len(caps.gdn_layers),
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        idx_hd=idx_hd,
        idx_kpool=idx_kpool,
        ple_index=ple_index,
        hc=hc,
        gdn_nk=gdn_nk,
        gdn_nv=gdn_nv,
        gdn_dk=gdn_dk,
        gdn_dv=gdn_dv,
        gdn_dconv=gdn_dconv,
        ple_conv_k=ple_conv_k,
        ple_ngram=ple_ngram,
        vocab=vocab,
        kv_type=eff_kv_type,
        has_mtp=0,
        enable_thinking=0,
    )
    page = Qwen4StatePage(
        envelope=env,
        header=hdr,
        layers=tuple(layer_states),
        ple_conv=ple_conv_arr,
        tok_hist=tok_arr,
        last_h_nextn=nextn_arr,
    )
    return encode_mhsp(page, quant=eff_rquant)


def extract_rapid_chsp_page(
    model: Any,
    prompt_cache: Sequence[Any],
    *,
    recurrent_quant: Any = None,
    kv_type: Any = None,
    model_fingerprint: bytes = b"\x00" * 32,
    tokenizer_fingerprint: bytes = b"\x00" * 32,
    adapter_fingerprint: bytes = b"\x00" * 32,
    prefix_token_sha256: bytes = b"\x00" * 32,
    tmax: int | None = None,
    last_hidden: np.ndarray | None = None,
    position_contract: bytes = b"cascade_nope_v1",
) -> bytes:
    """Extract a populated Cascade 3 / Nemotron-H MLX cache into canonical `CHSP` v1/v2 (`rec8`) bytes."""
    if not HAS_MONGRELKV:
        raise MongrelKVCompatibilityError("mongrelkv package is required for extraction")
    caps = describe_rapid_mongrelkv_capabilities(model)
    if not caps.supports_chsp:
        raise MongrelKVCompatibilityError(
            f"Model arch {caps.arch_family!r} does not support CHSP extraction"
        )
    expected_entries = len(caps.mamba2_layers) + len(caps.global_layers)
    if len(prompt_cache) != expected_entries:
        raise MongrelKVCompatibilityError(
            f"CHSP extraction expects {expected_entries} cache entries, got {len(prompt_cache)}"
        )

    args = getattr(model, "args", None)
    hidden = int(getattr(args, "hidden_size"))
    n_heads = int(getattr(args, "num_attention_heads"))
    n_kv_heads = int(getattr(args, "num_key_value_heads"))
    head_dim = int(getattr(args, "head_dim", None) or (hidden // n_heads))
    ssm_conv_kernel = int(getattr(args, "conv_kernel"))
    ssm_n_heads = int(getattr(args, "mamba_num_heads"))
    ssm_head_dim = int(getattr(args, "mamba_head_dim"))
    ssm_inner_size = ssm_n_heads * ssm_head_dim
    ssm_n_groups = int(getattr(args, "n_groups"))
    ssm_state_size = int(getattr(args, "ssm_state_size"))

    pattern_str = getattr(args, "hybrid_override_pattern", None)
    if isinstance(pattern_str, str) and pattern_str:
        layer_pattern = pattern_str.encode("ascii")
    elif isinstance(pattern_str, (list, tuple)) and pattern_str:
        layer_pattern = "".join(str(c) for c in pattern_str).encode("ascii")
    else:
        model_layers = _resolve_model_layers(model) or ()
        chars = []
        for ml in model_layers:
            bt = getattr(ml, "block_type", None)
            if isinstance(bt, str):
                bt = bt.lower()
            if bt == "m" or getattr(ml, "mamba", None) is not None:
                chars.append("M")
            elif bt in ("*", "a") or _classify_model_layer_for_mkkv(ml) == "full_attention":
                chars.append("*")
            else:
                chars.append("E")
        layer_pattern = "".join(chars).encode("ascii")

    eff_rquant = HybridRecurrentQuant.INT8_G32 if recurrent_quant is None else recurrent_quant
    eff_kv_type = CascadeKvType.F16 if kv_type is None else kv_type

    # Batch mx.eval to 1 call across all Mamba & Attention caches (I3).
    pending_mamba: list[tuple[mx.array, mx.array]] = []
    pending_attn: list[tuple[int, mx.array, mx.array]] = []
    eval_list: list[mx.array] = []
    for c_idx, entry in enumerate(prompt_cache):
        if _is_arrays_cache(entry):
            if len(entry.cache) < 2 or entry[0] is None or entry[1] is None:
                raise MongrelKVCompatibilityError(f"CHSP Mamba cache[{c_idx}] is empty")
            conv_mx = entry[0][0].astype(mx.float32)
            ssm_mx = entry[1][0].astype(mx.float32)
            pending_mamba.append((conv_mx, ssm_mx))
            eval_list.extend((conv_mx, ssm_mx))
        elif _is_plain_kv_cache(entry):
            k_s, v_s = _stage_kv_entry_f32(entry, c_idx)
            pending_attn.append((c_idx, k_s, v_s))
            eval_list.extend((k_s, v_s))
        else:
            raise MongrelKVCompatibilityError(
                f"Unsupported CHSP cache[{c_idx}] type {type(entry).__name__}"
            )
    if eval_list:
        mx.eval(*eval_list)

    mamba_layers: list[Any] = []
    for conv_mx, ssm_mx in pending_mamba:
        conv_np = np.ascontiguousarray(np.asarray(conv_mx, dtype=np.float32))
        ssm_np = np.ascontiguousarray(np.asarray(ssm_mx, dtype=np.float32))
        _check_finite_numpy(conv_np)
        _check_finite_numpy(ssm_np)
        mamba_layers.append(CascadeMambaLayer(conv_state=conv_np, ssm_state=ssm_np))

    attn_layers: list[Any] = []
    n_pos: int | None = None
    for c_idx, k_s, v_s in pending_attn:
        k_thd, v_thd = _finalize_kv_entry_thd_f32(k_s, v_s, c_idx)
        if n_pos is None:
            n_pos = int(k_thd.shape[0])
        elif int(k_thd.shape[0]) != n_pos:
            raise MongrelKVCompatibilityError(
                f"CHSP attention cache[{c_idx}] n_pos={k_thd.shape[0]} != {n_pos}"
            )
        attn_layers.append(
            CascadeAttnLayer(
                k_bytes=encode_hybrid_kv_tensor(k_thd, eff_kv_type),
                v_bytes=encode_hybrid_kv_tensor(v_thd, eff_kv_type),
            )
        )

    if n_pos is None or n_pos <= 0:
        raise MongrelKVCompatibilityError("CHSP extraction requires non-empty attention KV cache")

    lh_valid = 1
    lh_arr = (
        np.zeros((hidden,), dtype=np.float32)
        if last_hidden is None
        else np.ascontiguousarray(last_hidden, dtype=np.float32).reshape(hidden)
    )
    _check_finite_numpy(lh_arr)

    version = (
        HYBRID_STATE_PAGE_VERSION_V1
        if eff_rquant == HybridRecurrentQuant.FP32
        else HYBRID_STATE_PAGE_VERSION_V2
    )
    flags = 0
    if eff_rquant == HybridRecurrentQuant.INT8_G32:
        flags = HYBRID_FLAG_RECURRENT_QUANT_INT8_G32
    elif eff_rquant == HybridRecurrentQuant.BF16:
        flags = HYBRID_FLAG_RECURRENT_QUANT_BF16

    env = HybridEnvelope(
        magic=CHSP_MAGIC,
        version=version,
        flags=flags,
        header_bytes=HYBRID_ENVELOPE_BYTES + 58 + len(position_contract) + len(layer_pattern),
        payload_bytes=0,
        n_pos=n_pos,
        tmax=max(n_pos, int(tmax)) if tmax is not None else n_pos,
        model_fingerprint=model_fingerprint,
        tokenizer_fingerprint=tokenizer_fingerprint,
        adapter_fingerprint=adapter_fingerprint,
        prefix_token_sha256=prefix_token_sha256,
    )
    hdr = CascadeHeader(
        hidden=hidden,
        n_mamba=len(mamba_layers),
        n_attn=len(attn_layers),
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        rope_dim=0,
        ssm_conv_kernel=ssm_conv_kernel,
        ssm_inner_size=ssm_inner_size,
        ssm_n_groups=ssm_n_groups,
        ssm_state_size=ssm_state_size,
        ssm_n_heads=ssm_n_heads,
        ssm_head_dim=ssm_head_dim,
        kv_type=eff_kv_type,
        last_hidden_valid=lh_valid,
        position_contract=position_contract,
        layer_pattern=layer_pattern,
    )
    page = CascadeStatePage(
        envelope=env,
        header=hdr,
        mamba_layers=tuple(mamba_layers),
        attn_layers=tuple(attn_layers),
        last_hidden=lh_arr,
    )
    return encode_chsp(page, quant=eff_rquant)


def extract_rapid_mongrelkv_page(
    model: Any,
    prompt_cache: Sequence[Any],
    *,
    tok_hist: Sequence[int] | None = None,
    **kwargs: Any,
) -> bytes:
    """Unified auto-dispatch extractor routing Bolt MKKV, Qwen4 MHSP, and Cascade 3 CHSP."""
    caps = describe_rapid_mongrelkv_capabilities(model)
    if caps.supports_mkkv:
        return extract_rapid_mkkv_page(model, prompt_cache, **kwargs)
    if caps.supports_mhsp:
        if tok_hist is None:
            raise MongrelKVCompatibilityError("MHSP extraction requires tok_hist")
        return extract_rapid_mhsp_page(model, prompt_cache, tok_hist, **kwargs)
    if caps.supports_chsp:
        return extract_rapid_chsp_page(model, prompt_cache, **kwargs)
    raise MongrelKVCompatibilityError(
        f"Loaded model arch {caps.arch_family!r} does not support MongrelKV extraction"
    )
