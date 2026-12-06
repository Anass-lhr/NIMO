"""Windows/cross-platform USB tethering camera gateway discovery."""

import ipaddress
import logging
import re
import subprocess
from typing import Iterable

logger = logging.getLogger(__name__)

_USB_ADAPTER_HINTS = (
    "rndis",
    "remote ndis",
    "usb",
    "android",
    "apple mobile",
    "tether",
    "mobile device",
    "samsung",
    "xiaomi",
    "huawei",
    "oppo",
    "oneplus",
)
_EXCLUDED_ADAPTER_HINTS = (
    "vmware",
    "hyper-v",
    "wsl",
    "virtual",
    "bluetooth",
    "wi-fi",
    "wifi",
    "wireless",
    "802.11",
    "loopback",
    "teredo",
    "isatap",
)
_IPV4_RE = re.compile(r"\b((?:\d{1,3}\.){3}\d{1,3})\b")


def _is_valid_ipv4(addr: str) -> bool:
    try:
        ip = ipaddress.IPv4Address(addr)
        return not (ip.is_unspecified or ip.is_multicast)
    except ValueError:
        return False


def _in_android_usb_subnet(ips: Iterable[str]) -> bool:
    net = ipaddress.IPv4Network("192.168.42.0/24")
    for raw in ips:
        try:
            if ipaddress.IPv4Address(raw) in net:
                return True
        except ValueError:
            continue
    return False


def parse_ipconfig_usb_gateways(output: str) -> list[str]:
    """Parse `ipconfig /all` text (FR/EN Windows) and return USB tethering gateway IPs."""
    if not output:
        return []

    blocks: list[tuple[str, list[str]]] = []
    cur_header = ""
    cur_lines: list[str] = []

    for line in output.splitlines():
        if line and not line[0].isspace() and line.rstrip().endswith(":"):
            if cur_header:
                blocks.append((cur_header, cur_lines))
            cur_header = line.strip()
            cur_lines = []
        else:
            if cur_header:
                cur_lines.append(line)
    if cur_header:
        blocks.append((cur_header, cur_lines))

    gateways: list[str] = []
    seen: set[str] = set()

    for header, lines in blocks:
        desc = ""
        ipv4s: list[str] = []
        gws: list[str] = []
        in_gateway_block = False

        for line in lines:
            low = line.lower()
            stripped = line.strip()

            if "description" in low and ":" in line:
                desc = line.split(":", 1)[1].strip()
                in_gateway_block = False
                continue

            if ("ipv4" in low or "adresse ip" in low) and ":" in line:
                rhs = line.split(":", 1)[1]
                for m in _IPV4_RE.findall(rhs):
                    if _is_valid_ipv4(m):
                        ipv4s.append(m)
                in_gateway_block = False
                continue

            if ("default gateway" in low or "passerelle par d" in low) and ":" in line:
                rhs = line.split(":", 1)[1]
                for m in _IPV4_RE.findall(rhs):
                    if _is_valid_ipv4(m):
                        gws.append(m)
                in_gateway_block = True
                continue

            if in_gateway_block:
                if ":" in line:
                    in_gateway_block = False
                elif stripped:
                    for m in _IPV4_RE.findall(stripped):
                        if _is_valid_ipv4(m):
                            gws.append(m)

        if not gws:
            continue

        identity = f"{header} {desc}".lower()
        if any(bad in identity for bad in _EXCLUDED_ADAPTER_HINTS):
            continue

        is_usb = any(good in identity for good in _USB_ADAPTER_HINTS) or _in_android_usb_subnet(ipv4s)
        if not is_usb:
            continue

        for gw in gws:
            if gw not in seen:
                seen.add(gw)
                gateways.append(gw)

    return gateways


def detect_usb_tethering_gateways(timeout_s: float = 2.0) -> list[str]:
    """Run `ipconfig /all` and detect active phone USB tethering gateway IPs."""
    kwargs: dict = {
        "capture_output": True,
        "timeout": timeout_s,
    }
    if hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

    try:
        proc = subprocess.run(["ipconfig", "/all"], **kwargs)
    except Exception as exc:
        logger.debug("USB tethering discovery skipped (`ipconfig` failed): %s", exc)
        return []

    raw_bytes = proc.stdout or b""
    decoded = ""
    for enc in ("utf-8", "cp850", "cp1252", "mbcs"):
        try:
            decoded = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if not decoded:
        decoded = raw_bytes.decode("latin-1", errors="ignore")

    return parse_ipconfig_usb_gateways(decoded)


def build_usb_camera_candidates(port: int = 8080, path: str = "/video") -> list[tuple[str, str]]:
    """Build ordered (url, mode) candidates prioritizing USB tethering over ADB localhost."""
    clean_path = (path or "/video").strip()
    if not clean_path.startswith("/"):
        clean_path = f"/{clean_path}"
    safe_port = int(port)

    candidates: list[tuple[str, str]] = []
    for gw in detect_usb_tethering_gateways():
        candidates.append((f"http://{gw}:{safe_port}{clean_path}", "usb_tethering"))

    candidates.append((f"http://127.0.0.1:{safe_port}{clean_path}", "adb_usb"))
    return candidates
