from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class ExotelConfig:
    account_sid: str
    api_key: str
    api_token: str
    exophone: str
    subdomain: str
    public_wss_url: str

    @classmethod
    def from_env(cls) -> "ExotelConfig":
        return cls(
            account_sid=os.environ.get("EXOTEL_ACCOUNT_SID", "").strip(),
            api_key=os.environ.get("EXOTEL_API_KEY", "").strip(),
            api_token=os.environ.get("EXOTEL_API_TOKEN", "").strip(),
            exophone=os.environ.get("EXOTEL_EXOPHONE", "").strip(),
            subdomain=os.environ.get("EXOTEL_SUBDOMAIN", "api.exotel.com").strip() or "api.exotel.com",
            public_wss_url=os.environ.get("EXOTEL_PUBLIC_WSS_URL", "").strip(),
        )

    def is_configured(self) -> bool:
        return bool(self.account_sid and self.api_key and self.api_token and self.exophone)


class ExotelTelephonyAdapter:
    """
    Exotel Connect / Voice AI adapter supporting live REST origination (when credentials exist)
    plus deterministic loopback simulation using the identical Exotel WebSocket wire protocol.
    Never logs or serializes credentials into call transcripts or DB records.
    """

    def __init__(self, config: ExotelConfig | None = None) -> None:
        self.config = config or ExotelConfig.from_env()

    def preflight(self, provider_mode: str, *, allow_local_relay_for_sim: bool = True) -> dict[str, Any]:
        mode = (provider_mode or "loopback_sim").strip().lower()
        if mode == "loopback_sim":
            return {"ok": True, "provider": "loopback_sim", "caller_id": "SIMULATED_EXOPHONE"}

        if mode == "exotel":
            if not self.config.is_configured():
                return {
                    "ok": False,
                    "provider": "exotel",
                    "error": (
                        "Exotel credentials missing from environment "
                        "(require EXOTEL_ACCOUNT_SID, EXOTEL_API_KEY, EXOTEL_API_TOKEN, EXOTEL_EXOPHONE)."
                    ),
                }
            if not self.config.public_wss_url.startswith("wss://"):
                return {
                    "ok": False,
                    "provider": "exotel",
                    "error": "EXOTEL_PUBLIC_WSS_URL must be an authenticated wss:// endpoint reachable by Exotel.",
                }
            return {
                "ok": True,
                "provider": "exotel",
                "caller_id": self.config.exophone,
                "public_wss_url": self.config.public_wss_url,
            }

        return {"ok": False, "provider": mode, "error": f"Unsupported telephony provider '{mode}'"}

    def initiate_outbound_call(
        self,
        *,
        provider_mode: str,
        call_id: str,
        to_e164: str,
        media_ws_path: str,
        max_duration_seconds: int,
    ) -> dict[str, Any]:
        mode = (provider_mode or "loopback_sim").strip().lower()
        if mode == "loopback_sim":
            return {
                "ok": True,
                "provider": "loopback_sim",
                "provider_call_sid": f"exosim_{uuid.uuid4().hex[:14]}",
                "caller_id": "SIMULATED_EXOPHONE",
            }

        pf = self.preflight("exotel")
        if not pf["ok"]:
            raise RuntimeError(pf["error"])

        base_wss = self.config.public_wss_url.rstrip("/")
        stream_wss = f"{base_wss}{media_ws_path}"
        url = f"https://{self.config.subdomain}/v1/Accounts/{self.config.account_sid}/Calls/connect.json"
        form_data = {
            "From": self.config.exophone,
            "To": to_e164,
            "CallerId": self.config.exophone,
            "TimeLimit": str(max_duration_seconds),
            "CustomField": call_id,
            "StreamUrl": stream_wss,
        }
        with httpx.Client(timeout=20.0) as client:
            r = client.post(url, data=form_data, auth=(self.config.api_key, self.config.api_token))
            r.raise_for_status()
            payload = r.json()
        sid = ((payload.get("Call") or {}).get("Sid")) or payload.get("Sid") or f"exo_{uuid.uuid4().hex[:12]}"
        return {
            "ok": True,
            "provider": "exotel",
            "provider_call_sid": sid,
            "caller_id": self.config.exophone,
        }

    def hangup_remote_call(self, *, provider_mode: str, provider_call_sid: str) -> bool:
        if (provider_mode or "loopback_sim") != "exotel" or not self.config.is_configured():
            return True
        url = f"https://{self.config.subdomain}/v1/Accounts/{self.config.account_sid}/Calls/{provider_call_sid}.json"
        try:
            with httpx.Client(timeout=10.0) as client:
                r = client.post(url, data={"Status": "completed"}, auth=(self.config.api_key, self.config.api_token))
                return r.status_code < 400
        except Exception:
            return False
