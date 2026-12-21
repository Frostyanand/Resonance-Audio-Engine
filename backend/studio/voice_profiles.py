"""Managed voice identity registry, reference audio QC, conditioning cache, consent policy, and deletion cascade."""

from __future__ import annotations

import json
import math
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .artifacts import ArtifactStore, utc_now_iso
from .cache import StudioCacheManager, build_cache_key
from .db import StudioDatabase
from .errors import StudioError
from .paths import StudioPaths

ALLOWED_CONSENT_SCOPES: frozenset[str] = frozenset(
    {"personal_output", "narration", "demo", "accessibility"}
)
FORBIDDEN_CONSENT_SCOPES: frozenset[str] = frozenset(
    {"impersonation", "caller_id_spoof", "auth_bypass", "phone_impersonation"}
)

BUILTIN_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "voice_id": "jarvis_warm_en",
        "display_name": "Jarvis Warm English (Kokoro Heart)",
        "kind": "preset",
        "backend_model": "studio/kokoro-int8-en",
        "speaker_name": "af_heart",
        "language": "en-US",
        "owner": "jarvis_system",
        "permission_source": "builtin_apache2_preset",
        "consent_scope": "personal_output",
        "explicit_consent": True,
        "retention_policy": "system_immutable",
        "allow_phone_calls": True,
        "fallback_voice_id": "jarvis_indian_en",
        "metadata": {"supported_languages": ["en-US", "en-GB"]},
    },
    {
        "voice_id": "jarvis_calm_en",
        "display_name": "Jarvis Calm English (Kokoro Michael)",
        "kind": "preset",
        "backend_model": "studio/kokoro-int8-en",
        "speaker_name": "am_michael",
        "language": "en-US",
        "owner": "jarvis_system",
        "permission_source": "builtin_apache2_preset",
        "consent_scope": "personal_output",
        "explicit_consent": True,
        "retention_policy": "system_immutable",
        "allow_phone_calls": True,
        "fallback_voice_id": "jarvis_warm_en",
        "metadata": {"supported_languages": ["en-US"]},
    },
    {
        "voice_id": "jarvis_british_en",
        "display_name": "Jarvis British English (Kokoro Emma)",
        "kind": "preset",
        "backend_model": "studio/kokoro-int8-en",
        "speaker_name": "bf_emma",
        "language": "en-GB",
        "owner": "jarvis_system",
        "permission_source": "builtin_apache2_preset",
        "consent_scope": "personal_output",
        "explicit_consent": True,
        "retention_policy": "system_immutable",
        "allow_phone_calls": True,
        "fallback_voice_id": "jarvis_warm_en",
        "metadata": {"supported_languages": ["en-GB"]},
    },
    {
        "voice_id": "jarvis_british_male_en",
        "display_name": "Jarvis British Male (Kokoro Daniel)",
        "kind": "preset",
        "backend_model": "studio/kokoro-int8-en",
        "speaker_name": "bm_daniel",
        "language": "en-GB",
        "owner": "jarvis_system",
        "permission_source": "builtin_apache2_preset",
        "consent_scope": "personal_output",
        "explicit_consent": True,
        "retention_policy": "system_immutable",
        "allow_phone_calls": True,
        "fallback_voice_id": "jarvis_calm_en",
        "metadata": {"supported_languages": ["en-GB", "en-US"]},
    },
    {
        "voice_id": "jarvis_british_george_en",
        "display_name": "Jarvis British Elder (Kokoro George)",
        "kind": "preset",
        "backend_model": "studio/kokoro-int8-en",
        "speaker_name": "bm_george",
        "language": "en-GB",
        "owner": "jarvis_system",
        "permission_source": "builtin_apache2_preset",
        "consent_scope": "personal_output",
        "explicit_consent": True,
        "retention_policy": "system_immutable",
        "allow_phone_calls": True,
        "fallback_voice_id": "jarvis_british_male_en",
        "metadata": {"supported_languages": ["en-GB"]},
    },
    {
        "voice_id": "jarvis_indian_en",
        "display_name": "Jarvis Indian English Female (Indic Tiny)",
        "kind": "preset",
        "backend_model": "studio/indic-tiny-tts-english",
        "speaker_name": "female",
        "language": "en-IN",
        "owner": "jarvis_system",
        "permission_source": "builtin_mit_preset",
        "consent_scope": "personal_output",
        "explicit_consent": True,
        "retention_policy": "system_immutable",
        "allow_phone_calls": True,
        "fallback_voice_id": "jarvis_warm_en",
        "metadata": {"supported_languages": ["en-IN", "en"]},
    },
    {
        "voice_id": "jarvis_indian_male_en",
        "display_name": "Jarvis Indian English Male (Indic Tiny)",
        "kind": "preset",
        "backend_model": "studio/indic-tiny-tts-english",
        "speaker_name": "male",
        "language": "en-IN",
        "owner": "jarvis_system",
        "permission_source": "builtin_mit_preset",
        "consent_scope": "personal_output",
        "explicit_consent": True,
        "retention_policy": "system_immutable",
        "allow_phone_calls": True,
        "fallback_voice_id": "jarvis_indian_en",
        "metadata": {"supported_languages": ["en-IN", "en"]},
    },
)

_RAW_SPEAKER_PRESET_MAP: dict[str, str] = {
    "af_heart": "studio/kokoro-int8-en",
    "af_bella": "studio/kokoro-int8-en",
    "af_sarah": "studio/kokoro-int8-en",
    "af_nova": "studio/kokoro-int8-en",
    "am_adam": "studio/kokoro-int8-en",
    "am_michael": "studio/kokoro-int8-en",
    "bf_emma": "studio/kokoro-int8-en",
    "bm_daniel": "studio/kokoro-int8-en",
    "bm_george": "studio/kokoro-int8-en",
    "female": "studio/indic-tiny-tts-english",
    "male": "studio/indic-tiny-tts-english",
}


def inspect_and_prepare_reference(src_path: Path, dest_wav_path: Path) -> dict[str, Any]:
    """Validate reference audio quality, trim silence, resample cleanly to 24 kHz mono float32."""
    if not src_path.is_file():
        raise StudioError(
            f"Reference audio file not found: {src_path}",
            error_code="reference_not_found",
            stage="voice_qc",
            retryable=False,
            status_code=404,
        )

    samples, sr = sf.read(str(src_path), dtype="float32")
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1).astype(np.float32)
    if not np.all(np.isfinite(arr)):
        raise StudioError(
            "Reference audio contains NaN or Inf values",
            error_code="reference_qc_failed",
            stage="voice_qc",
            retryable=False,
            status_code=422,
        )

    target_sr = 24000
    if sr != target_sr and len(arr) > 0:
        g = math.gcd(int(sr), target_sr)
        arr = resample_poly(arr, target_sr // g, int(sr) // g).astype(np.float32)

    raw_peak = float(np.max(np.abs(arr))) if len(arr) > 0 else 0.0
    clipped_ratio = float(np.mean(np.abs(arr) >= 0.999)) if len(arr) > 0 else 0.0
    if clipped_ratio > 0.03:
        raise StudioError(
            f"Reference audio is heavily clipped ({clipped_ratio * 100:.1f}% samples >= 0.999)",
            error_code="reference_qc_failed",
            stage="voice_qc",
            retryable=False,
            status_code=422,
            details={"clipped_ratio": round(clipped_ratio, 4)},
        )

    # Energy trim (> -45 dBFS) preserving 80ms context padding
    abs_arr = np.abs(arr)
    active = np.where(abs_arr > 0.0056)[0]
    if len(active) == 0:
        raise StudioError(
            "Reference audio is silent or below noise floor",
            error_code="reference_qc_failed",
            stage="voice_qc",
            retryable=False,
            status_code=422,
        )
    pad = int(0.08 * target_sr)
    start_idx = max(0, int(active[0]) - pad)
    end_idx = min(len(arr), int(active[-1]) + 1 + pad)
    trimmed = arr[start_idx:end_idx]

    dur_s = round(len(trimmed) / float(target_sr), 3)
    if dur_s < 1.5 or dur_s > 45.0:
        raise StudioError(
            f"Trimmed reference speech duration must be 1.5s-45.0s (got {dur_s}s)",
            error_code="reference_qc_failed",
            stage="voice_qc",
            retryable=False,
            status_code=422,
            details={"duration_s": dur_s},
        )

    rms = float(np.sqrt(np.mean(trimmed**2)))
    rms_dbfs = round(20.0 * math.log10(max(1e-7, rms)), 2)
    # Estimate simple frame noise floor vs speech peak RMS
    win = max(1, int(0.02 * target_sr))
    frames = trimmed[: (len(trimmed) // win) * win].reshape(-1, win)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1)) if len(frames) > 0 else np.array([rms])
    noise_floor = float(np.percentile(frame_rms, 10))
    speech_lvl = float(np.percentile(frame_rms, 90))
    snr_db = round(20.0 * math.log10(max(1e-7, speech_lvl) / max(1e-7, noise_floor)), 2)

    if rms_dbfs < -42.0:
        raise StudioError(
            f"Reference audio level too quiet ({rms_dbfs} dBFS < -42 dBFS)",
            error_code="reference_qc_failed",
            stage="voice_qc",
            retryable=False,
            status_code=422,
            details={"rms_dbfs": rms_dbfs},
        )

    # Peak normalize slightly if hot while preserving dynamics
    if raw_peak > 0.98:
        trimmed = (trimmed * (0.95 / raw_peak)).astype(np.float32)

    dest_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest_wav_path), trimmed, target_sr, subtype="FLOAT")

    return {
        "ok": True,
        "sample_rate": target_sr,
        "duration_s": dur_s,
        "rms_dbfs": rms_dbfs,
        "snr_db": snr_db,
        "clipped_ratio": round(clipped_ratio, 5),
        "trimmed_path": str(dest_wav_path),
    }


class VoiceProfileRegistry:
    """SQLite-backed voice profile store with consent gating, QC prep, conditioning cache, and deletion cascade."""

    def __init__(
        self,
        db: StudioDatabase,
        paths: StudioPaths,
        cache: StudioCacheManager,
        artifacts: ArtifactStore,
    ) -> None:
        self.db = db
        self.paths = paths
        self.cache = cache
        self.artifacts = artifacts
        self.profiles_dir = self.paths.data_dir / "voice_profiles"
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_builtin_presets()

    def _ensure_builtin_presets(self) -> None:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            for p in BUILTIN_PRESETS:
                existing = conn.execute(
                    "SELECT voice_id FROM studio_voice_profiles WHERE voice_id = ?",
                    (p["voice_id"],),
                ).fetchone()
                if existing is not None:
                    continue
                conn.execute(
                    """
                    INSERT INTO studio_voice_profiles (
                        voice_id, display_name, kind, backend_model, speaker_name, language,
                        owner, permission_source, consent_scope, explicit_consent, consent_id,
                        retention_policy, allow_phone_calls, fallback_voice_id, status,
                        metadata_json, created_utc, updated_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)
                    """,
                    (
                        p["voice_id"],
                        p["display_name"],
                        p["kind"],
                        p["backend_model"],
                        p["speaker_name"],
                        p["language"],
                        p["owner"],
                        p["permission_source"],
                        p["consent_scope"],
                        1 if p["explicit_consent"] else 0,
                        f"preset_{p['voice_id']}",
                        p["retention_policy"],
                        1 if p["allow_phone_calls"] else 0,
                        p["fallback_voice_id"],
                        json.dumps(p["metadata"]),
                        now,
                        now,
                    ),
                )

    def _row_to_dict(self, row: Any) -> dict[str, Any]:
        d = dict(row)
        d["explicit_consent"] = bool(d["explicit_consent"])
        d["allow_phone_calls"] = bool(d["allow_phone_calls"])
        d["reference_qc"] = json.loads(d.pop("reference_qc_json") or "{}")
        d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
        return d

    def list_profiles(self, *, include_deleted: bool = False) -> list[dict[str, Any]]:
        with self.db.transaction() as conn:
            if include_deleted:
                rows = conn.execute("SELECT * FROM studio_voice_profiles ORDER BY kind DESC, voice_id ASC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM studio_voice_profiles WHERE status = 'active' ORDER BY kind DESC, voice_id ASC"
                ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_profile(self, voice_id: str) -> dict[str, Any] | None:
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM studio_voice_profiles WHERE voice_id = ?", (voice_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def resolve_voice(self, voice_id: str | None, *, context: str = "studio") -> dict[str, Any]:
        vid = (voice_id or "").strip() or "jarvis_warm_en"
        rec = self.get_profile(vid)
        if rec is not None:
            if rec["status"] != "active":
                raise StudioError(
                    f"Voice profile '{vid}' has been deleted",
                    error_code="voice_deleted",
                    stage="voice_profile",
                    retryable=False,
                    status_code=410,
                )
            if context == "phone_call" and (rec["kind"] == "cloned" or not rec["allow_phone_calls"]):
                raise StudioError(
                    f"Voice profile '{vid}' cannot be used for outbound telephony calls",
                    error_code="voice_telephony_forbidden",
                    stage="voice_policy",
                    retryable=False,
                    status_code=403,
                )
            return rec

        if vid in _RAW_SPEAKER_PRESET_MAP:
            return {
                "voice_id": vid,
                "display_name": f"Speaker preset ({vid})",
                "kind": "preset",
                "backend_model": _RAW_SPEAKER_PRESET_MAP[vid],
                "speaker_name": vid,
                "language": "en-IN" if _RAW_SPEAKER_PRESET_MAP[vid] == "studio/indic-tiny-tts-english" else "en-US",
                "consent_id": f"preset_{vid}",
                "allow_phone_calls": True,
                "fallback_voice_id": "jarvis_warm_en",
                "reference_audio_path": "",
                "reference_text": "",
                "conditioning_cache_key": "",
                "status": "active",
            }

        raise StudioError(
            f"Unknown voice_id '{vid}'",
            error_code="voice_not_found",
            stage="voice_profile",
            retryable=False,
            status_code=404,
        )

    def register_cloned_profile(
        self,
        *,
        display_name: str,
        owner: str,
        permission_source: str,
        consent_scope: str,
        explicit_consent: bool,
        reference_artifact_id: str = "",
        reference_audio_path: str = "",
        reference_text: str = "",
        language: str = "en-US",
        backend_model: str = "k2-fsa/OmniVoice",
        speaker_name: str = "af_heart",
        voice_id: str = "",
    ) -> dict[str, Any]:
        if backend_model.strip() == "studio/kokoro-int8-en":
            raise StudioError(
                "Model 'studio/kokoro-int8-en' does not support zero-shot reference cloning; use 'k2-fsa/OmniVoice' or 'studio/moss-tts-nano-100m'",
                error_code="cloning_unsupported_by_model",
                stage="voice_profile",
                retryable=False,
                status_code=400,
            )
        if not explicit_consent:
            raise StudioError(
                "explicit_consent must be True to create a cloned voice profile",
                error_code="consent_required",
                stage="voice_consent",
                retryable=False,
                status_code=400,
            )

        clean_owner = (owner or "").strip()
        clean_perm = (permission_source or "").strip()
        if not clean_owner or not clean_perm:
            raise StudioError(
                "Both owner and permission_source are required for cloned voice provenance",
                error_code="provenance_required",
                stage="voice_consent",
                retryable=False,
                status_code=400,
            )

        scope = (consent_scope or "").strip().lower()
        if scope in FORBIDDEN_CONSENT_SCOPES:
            raise StudioError(
                f"Consent scope '{scope}' is strictly prohibited",
                error_code="forbidden_consent_scope",
                stage="voice_consent",
                retryable=False,
                status_code=403,
            )
        if scope not in ALLOWED_CONSENT_SCOPES:
            raise StudioError(
                f"Invalid consent_scope '{scope}'; allowed: {sorted(ALLOWED_CONSENT_SCOPES)}",
                error_code="invalid_consent_scope",
                stage="voice_consent",
                retryable=False,
                status_code=400,
            )

        clean_name = (display_name or "").strip()
        if not clean_name:
            raise StudioError("display_name is required", error_code="invalid_profile", stage="voice_profile", retryable=False, status_code=400)

        if reference_artifact_id:
            src_path = self.artifacts.resolve_artifact_path(reference_artifact_id)
        elif reference_audio_path:
            src_path = Path(reference_audio_path)
        else:
            raise StudioError(
                "reference_artifact_id or reference_audio_path is required",
                error_code="missing_reference_audio",
                stage="voice_profile",
                retryable=False,
                status_code=400,
            )

        slug = re.sub(r"[^a-z0-9_]+", "_", clean_name.lower()).strip("_")[:24] or "custom"
        vid = (voice_id or f"clone_{slug}_{uuid.uuid4().hex[:6]}").strip()
        if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$", vid):
            raise StudioError(
                f"Invalid voice_id '{vid}': must match [A-Za-z0-9][A-Za-z0-9_-]{{0,63}}",
                error_code="invalid_voice_id",
                stage="voice_profile",
                retryable=False,
                status_code=400,
            )
        profile_dir = (self.profiles_dir / vid).resolve()
        if profile_dir.parent != self.profiles_dir.resolve():
            raise StudioError(
                "Invalid voice_id path escape",
                error_code="invalid_voice_id",
                stage="voice_profile",
                retryable=False,
                status_code=400,
            )
        with self.db.transaction() as conn:
            exists = conn.execute("SELECT 1 FROM studio_voice_profiles WHERE voice_id = ?", (vid,)).fetchone()
        if exists:
            raise StudioError(
                f"Voice profile '{vid}' already exists",
                error_code="voice_already_exists",
                stage="voice_profile",
                retryable=False,
                status_code=409,
            )
        norm_ref = profile_dir / "reference_24k.wav"

        qc = inspect_and_prepare_reference(src_path, norm_ref)
        ref_bytes = norm_ref.read_bytes()
        cond_key = build_cache_key("spk_cond", vid, backend_model, len(ref_bytes), qc["duration_s"])
        cond_payload = {
            "voice_id": vid,
            "backend_model": backend_model,
            "speaker_name": speaker_name,
            "reference_audio_path": str(norm_ref),
            "reference_text": reference_text,
            "qc": qc,
        }
        self.cache.put_bytes(
            "speaker_conditioning",
            cond_key,
            json.dumps(cond_payload).encode("utf-8"),
            ext=".json",
            pinned=True,
            metadata={"voice_id": vid, "owner": clean_owner},
        )

        consent_id = f"cns_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO studio_voice_profiles (
                    voice_id, display_name, kind, backend_model, speaker_name, language,
                    owner, permission_source, consent_scope, explicit_consent, consent_id,
                    retention_policy, allow_phone_calls, fallback_voice_id,
                    reference_artifact_id, reference_audio_path, reference_text,
                    conditioning_cache_key, reference_qc_json, status, metadata_json,
                    created_utc, updated_utc
                ) VALUES (?, ?, 'cloned', ?, ?, ?, ?, ?, ?, 1, ?, 'user_managed', 0, 'jarvis_warm_en', ?, ?, ?, ?, ?, 'active', ?, ?, ?)
                """,
                (
                    vid,
                    clean_name,
                    backend_model,
                    speaker_name,
                    language,
                    clean_owner,
                    clean_perm,
                    scope,
                    consent_id,
                    reference_artifact_id,
                    str(norm_ref),
                    reference_text,
                    cond_key,
                    json.dumps(qc),
                    json.dumps({"qc": qc}),
                    now,
                    now,
                ),
            )
        return self.get_profile(vid) or {}

    def get_or_warm_conditioning(self, profile: dict[str, Any]) -> tuple[dict[str, Any] | None, bool]:
        """Look up cached speaker conditioning entry (`cache_hit` boolean) or rebuild cleanly."""
        cond_key = str(profile.get("conditioning_cache_key") or "").strip()
        if not cond_key:
            return None, False
        hit = self.cache.get("speaker_conditioning", cond_key)
        if hit is not None:
            return json.loads(hit.file_path.read_text(encoding="utf-8")), True

        ref_path = Path(str(profile.get("reference_audio_path") or ""))
        if not ref_path.is_file():
            return None, False
        rebuilt = {
            "voice_id": profile["voice_id"],
            "backend_model": profile["backend_model"],
            "speaker_name": profile["speaker_name"],
            "reference_audio_path": str(ref_path),
            "reference_text": profile.get("reference_text", ""),
            "qc": profile.get("reference_qc", {}),
        }
        self.cache.put_bytes(
            "speaker_conditioning",
            cond_key,
            json.dumps(rebuilt).encode("utf-8"),
            ext=".json",
            pinned=True,
            metadata={"voice_id": profile["voice_id"]},
        )
        return rebuilt, False

    def delete_profile(self, voice_id: str) -> dict[str, Any]:
        """Full deletion cascade: remove profile row, reference files, and speaker conditioning cache."""
        rec = self.get_profile(voice_id)
        if rec is None:
            raise StudioError(
                f"Voice profile '{voice_id}' not found",
                error_code="voice_not_found",
                stage="voice_profile",
                retryable=False,
                status_code=404,
            )
        if rec.get("retention_policy") == "system_immutable":
            raise StudioError(
                f"System preset voice '{voice_id}' cannot be deleted",
                error_code="voice_immutable",
                stage="voice_profile",
                retryable=False,
                status_code=403,
            )

        cond_key = str(rec.get("conditioning_cache_key") or "").strip()
        cond_invalidated = self.cache.invalidate("speaker_conditioning", cond_key) if cond_key else False

        profile_dir = self.profiles_dir / voice_id
        shutil.rmtree(profile_dir, ignore_errors=True)

        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE studio_voice_profiles
                SET status = 'deleted', reference_audio_path = '', conditioning_cache_key = '', updated_utc = ?
                WHERE voice_id = ?
                """,
                (now, voice_id),
            )
        return {
            "ok": True,
            "voice_id": voice_id,
            "deleted": True,
            "conditioning_cache_cleared": cond_invalidated,
        }
