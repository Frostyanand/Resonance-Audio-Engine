from __future__ import annotations

import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .config import EnginePaths, load_active_profile
from .storage import AudioStorage


ADAPTER_REVISION = "phase2-v1"
ALLOWED_CONSENT_SCOPES = frozenset({"personal_output", "narration", "demo", "accessibility"})
FORBIDDEN_CONSENT_SCOPES = frozenset({"impersonation", "caller_id_spoof", "auth_bypass", "phone_impersonation"})

BUILTIN_PRESETS: list[dict[str, Any]] = [
    {
        "voice_id": "jarvis_warm_en",
        "display_name": "Jarvis Warm English (Kokoro Heart)",
        "kind": "preset",
        "backend_model": "kokoro-int8-en",
        "speaker_name": "af_heart",
        "language": "en-US",
        "owner": "jarvis_system",
        "permission_source": "builtin_apache2_preset",
        "consent_scope": "personal_output",
        "explicit_consent": True,
        "retention_policy": "system_immutable",
        "allow_phone_calls": True,
        "fallback_voice_id": "jarvis_indian_en",
        "metadata": {"supported_languages": ["en-US", "en-GB"], "notes": "Co-resident CPU Kokoro G2P"},
    },
    {
        "voice_id": "jarvis_calm_en",
        "display_name": "Jarvis Calm English (Kokoro Michael)",
        "kind": "preset",
        "backend_model": "kokoro-int8-en",
        "speaker_name": "am_michael",
        "language": "en-US",
        "owner": "jarvis_system",
        "permission_source": "builtin_apache2_preset",
        "consent_scope": "personal_output",
        "explicit_consent": True,
        "retention_policy": "system_immutable",
        "allow_phone_calls": True,
        "fallback_voice_id": "jarvis_warm_en",
        "metadata": {"supported_languages": ["en-US"], "notes": "Calm low-pitched Kokoro voice"},
    },
    {
        "voice_id": "jarvis_indian_en",
        "display_name": "Jarvis Indian English (Indic Tiny Female)",
        "kind": "preset",
        "backend_model": "indic-tiny-tts-english",
        "speaker_name": "female",
        "language": "en-IN",
        "owner": "jarvis_system",
        "permission_source": "builtin_apache2_preset",
        "consent_scope": "personal_output",
        "explicit_consent": True,
        "retention_policy": "system_immutable",
        "allow_phone_calls": True,
        "fallback_voice_id": "jarvis_warm_en",
        "metadata": {"supported_languages": ["en-IN", "en"], "notes": "22.5M fast CPU Indian-English preset"},
    },
    {
        "voice_id": "jarvis_indian_male_en",
        "display_name": "Jarvis Indian English Male (Indic Tiny)",
        "kind": "preset",
        "backend_model": "indic-tiny-tts-english",
        "speaker_name": "male",
        "language": "en-IN",
        "owner": "jarvis_system",
        "permission_source": "builtin_apache2_preset",
        "consent_scope": "personal_output",
        "explicit_consent": True,
        "retention_policy": "system_immutable",
        "allow_phone_calls": True,
        "fallback_voice_id": "jarvis_indian_en",
        "metadata": {"supported_languages": ["en-IN", "en"], "notes": "Fast CPU male Indian-English preset"},
    },
    {
        "voice_id": "companion_expressive_en",
        "display_name": "Companion Expressive English (Qwen3-TTS / Kokoro Fallback)",
        "kind": "preset",
        "backend_model": "qwen3-tts-0.6b-custom",
        "speaker_name": "Vivian",
        "language": "en-US",
        "owner": "jarvis_system",
        "permission_source": "builtin_apache2_preset",
        "consent_scope": "personal_output",
        "explicit_consent": True,
        "retention_policy": "system_immutable",
        "allow_phone_calls": True,
        "fallback_voice_id": "jarvis_warm_en",
        "metadata": {"supported_languages": ["en-US", "en"], "notes": "Uses Qwen3-TTS CustomVoice when installed; falls back cleanly to jarvis_warm_en"},
    },
]

_RAW_SPEAKER_PRESET_MAP = {
    "af_heart": "kokoro-int8-en",
    "af_bella": "kokoro-int8-en",
    "af_sarah": "kokoro-int8-en",
    "am_adam": "kokoro-int8-en",
    "am_michael": "kokoro-int8-en",
    "bf_emma": "kokoro-int8-en",
    "bm_george": "kokoro-int8-en",
    "female": "indic-tiny-tts-english",
    "male": "indic-tiny-tts-english",
}


class VoiceRegistry:
    """Managed voice identity registry enforcing provenance, consent, and safe deletion."""

    def __init__(self, paths: EnginePaths, storage: AudioStorage) -> None:
        self.paths = paths
        self.storage = storage
        self.voice_profiles_dir = self.paths.workspace_root / "voice_profiles"
        self.voice_profiles_dir.mkdir(parents=True, exist_ok=True)
        self._catalog_by_id = self._load_catalog_map()
        self._ensure_builtin_presets()

    def _load_catalog_map(self) -> dict[str, dict[str, Any]]:
        cat_path = self.paths.module_root / "config" / "models_catalog.json"
        if not cat_path.is_file():
            return {}
        data = json.loads(cat_path.read_text(encoding="utf-8"))
        return {m["id"]: m for m in data.get("models", []) if "id" in m}

    def _model_revision(self, model_id: str) -> str:
        meta = self._catalog_by_id.get(model_id) or {}
        return str(meta.get("revision") or meta.get("phase") or "local")

    def _ensure_builtin_presets(self) -> None:
        for p in BUILTIN_PRESETS:
            existing = self.storage.get_voice_profile(p["voice_id"])
            if not existing:
                rec = dict(p)
                rec["model_revision"] = self._model_revision(p["backend_model"])
                rec["adapter_revision"] = ADAPTER_REVISION
                self.storage.upsert_voice_profile(rec)

    def default_cloning_backend(self) -> str:
        """Select strongest cloning backend matching active hardware profile & installed models."""
        prof = load_active_profile(self.paths)
        exp = prof.get("expressive_tts") or {}
        candidate = exp.get("model") or ""
        qwen_base_dir = self.paths.models_audio_root / "tts" / "qwen3-tts-0.6b-base"
        moss_dir = self.paths.models_audio_root / "tts" / "moss-tts-nano-100m"
        if qwen_base_dir.is_dir() and (qwen_base_dir / ".installed.json").is_file():
            return "qwen3-tts-0.6b-base"
        if moss_dir.is_dir() and (moss_dir / ".installed.json").is_file():
            return "moss-tts-nano-100m"
        if candidate == "qwen3-tts-0.6b-base":
            return "qwen3-tts-0.6b-base"
        if prof.get("selected_profile") in {"mid_12gb", "workstation_24gb"}:
            return "qwen3-tts-0.6b-base"
        return "moss-tts-nano-100m"

    def list_profiles(self, *, include_deleted: bool = False) -> list[dict[str, Any]]:
        return self.storage.list_voice_profiles(include_deleted=include_deleted)

    def get_profile(self, voice_id: str) -> dict[str, Any] | None:
        return self.storage.get_voice_profile(voice_id)

    def resolve_voice(self, voice_id: str | None, *, context: str = "conversation") -> dict[str, Any]:
        """Resolve voice_id -> managed profile with deleted and phone-call policy enforcement."""
        vid = (voice_id or "").strip()
        if not vid:
            prof = load_active_profile(self.paths)
            default_tts = (prof.get("live_voice") or {}).get("tts_model", "kokoro-int8-en")
            vid = "jarvis_indian_en" if default_tts == "indic-tiny-tts-english" else "jarvis_warm_en"

        rec = self.storage.get_voice_profile(vid)
        if rec:
            if rec.get("status") != "active":
                raise KeyError(f"Voice profile '{vid}' has been deleted")
            if context == "phone_call" and (rec.get("kind") == "cloned" or not rec.get("allow_phone_calls")):
                raise PermissionError(
                    f"Voice profile '{vid}' is not permitted for outbound phone calls (policy requires approved synthetic preset)"
                )
            return rec

        # Allow direct speaker IDs (e.g. 'af_heart', 'female') transparently as ephemeral preset descriptors
        if vid in _RAW_SPEAKER_PRESET_MAP:
            return {
                "voice_id": vid,
                "display_name": f"Speaker preset ({vid})",
                "kind": "preset",
                "backend_model": _RAW_SPEAKER_PRESET_MAP[vid],
                "speaker_name": vid,
                "language": "en-IN" if _RAW_SPEAKER_PRESET_MAP[vid] == "indic-tiny-tts-english" else "en-US",
                "allow_phone_calls": True,
                "fallback_voice_id": "jarvis_warm_en",
                "status": "active",
            }

        raise KeyError(f"Unknown voice profile: '{vid}'")

    def register_cloned_profile(
        self,
        *,
        display_name: str,
        owner: str,
        permission_source: str,
        consent_scope: str,
        explicit_consent: bool,
        reference_audio: str,
        reference_transcript: str = "",
        language: str = "en-US",
        backend_model: str = "",
        retention_policy: str = "user_managed",
        voice_id: str = "",
        fallback_voice_id: str = "jarvis_warm_en",
    ) -> dict[str, Any]:
        if not explicit_consent:
            raise ValueError("explicit_consent must be True to register a cloned voice profile")

        clean_owner = (owner or "").strip()
        clean_perm = (permission_source or "").strip()
        if not clean_owner or not clean_perm:
            raise ValueError("Both owner and permission_source are required for voice cloning provenance")

        scope = (consent_scope or "").strip().lower()
        if scope in FORBIDDEN_CONSENT_SCOPES:
            raise PermissionError(f"Consent scope '{scope}' is strictly prohibited by Jarvis Audio policy")
        if scope not in ALLOWED_CONSENT_SCOPES:
            raise ValueError(
                f"Invalid consent_scope '{scope}'. Allowed scopes: {sorted(ALLOWED_CONSENT_SCOPES)}"
            )

        clean_name = (display_name or "").strip()
        if not clean_name:
            raise ValueError("display_name is required")

        ref_path = self.storage.resolve_uri_to_path(reference_audio)
        samples, sr = sf.read(str(ref_path), dtype="float32")
        if samples.ndim > 1:
            samples = np.mean(samples, axis=1)
        dur_s = round(len(samples) / float(sr), 3)
        if dur_s < 1.5 or dur_s > 60.0:
            raise ValueError(f"Reference audio duration must be between 1.5s and 60.0s (got {dur_s}s)")

        slug = re.sub(r"[^a-z0-9_]+", "_", clean_name.lower()).strip("_")[:24] or "custom"
        vid = (voice_id or f"clone_{slug}_{uuid.uuid4().hex[:6]}").strip()
        existing = self.storage.get_voice_profile(vid)
        if existing and existing.get("kind") == "preset":
            raise ValueError(f"Cannot overwrite system preset '{vid}'")

        dest_dir = self.voice_profiles_dir / vid
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_wav = dest_dir / "reference.wav"
        sf.write(str(dest_wav), samples, int(sr))

        ref_art = self.storage.register_artifact(
            dest_wav,
            kind="voice_clone_reference",
            sample_rate=int(sr),
            channels=1,
            duration_s=dur_s,
            metadata={"voice_id": vid, "owner": clean_owner, "consent_scope": scope},
            artifact_id=f"vref_{uuid.uuid4().hex[:10]}",
            uri_namespace="voice-refs",
        )

        chosen_model = (backend_model or self.default_cloning_backend()).strip()
        rec = {
            "voice_id": vid,
            "display_name": clean_name,
            "kind": "cloned",
            "backend_model": chosen_model,
            "speaker_name": "",
            "language": (language or "en-US").strip(),
            "owner": clean_owner,
            "permission_source": clean_perm,
            "consent_scope": scope,
            "explicit_consent": True,
            "reference_audio_uri": ref_art["uri"],
            "reference_transcript": (reference_transcript or "").strip(),
            "model_revision": self._model_revision(chosen_model),
            "adapter_revision": ADAPTER_REVISION,
            "retention_policy": (retention_policy or "user_managed").strip(),
            "allow_phone_calls": False,  # Hard policy: cloned profiles never allowed on phone calls
            "fallback_voice_id": (fallback_voice_id or "jarvis_warm_en").strip(),
            "metadata": {
                "reference_duration_s": dur_s,
                "reference_sample_rate": int(sr),
                "supported_languages": [language or "en-US"],
                "limitations": "Cloned profiles are blocked from outbound phone calls and general tts_cache.",
            },
            "status": "active",
        }
        return self.storage.upsert_voice_profile(rec)

    def delete_voice_profile(self, voice_id: str, *, purge_files: bool = True) -> dict[str, Any]:
        vid = (voice_id or "").strip()
        rec = self.storage.get_voice_profile(vid)
        if not rec:
            raise KeyError(f"Unknown voice profile: '{vid}'")
        if rec.get("kind") == "preset":
            raise PermissionError(f"Built-in system preset '{vid}' cannot be deleted")

        ref_uri = rec.get("reference_audio_uri") or ""
        if purge_files and ref_uri:
            self.storage.delete_artifact(ref_uri)
        vdir = self.voice_profiles_dir / vid
        if purge_files and vdir.is_dir():
            shutil.rmtree(vdir, ignore_errors=True)

        invalidated = self.storage.invalidate_tts_cache_for_voice(vid)
        updated = self.storage.mark_voice_profile_deleted(vid)
        return {
            "ok": True,
            "voice_id": vid,
            "status": (updated or {}).get("status", "deleted"),
            "purged_files": purge_files,
            "invalidated_cache_entries": invalidated,
        }
