"""Central configuration and manual registry for the offline repair assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

BASE_DIR = Path(__file__).resolve().parent.parent
GUIDES_DIR = BASE_DIR / "guides"
SCHEMAS_DIR = BASE_DIR / "schemas"
DATA_DIR = BASE_DIR / "data"
EXTRACTED_DIR = DATA_DIR / "extracted"
INDEX_DIR = DATA_DIR / "index"
BIN_DIR = DATA_DIR / "bin"
EVAL_DIR = DATA_DIR / "eval_cases"
WEB_DIR = BASE_DIR / "web"

# Server / LAN configuration
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))

# Local Ollama configuration (100% offline)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
VLM_MODEL = os.getenv("VLM_MODEL", "qwen3.5:9b")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.5:9b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "qwen3-embedding:0.6b")

# Thinking controls — default OFF per user preference to avoid slow overthinking loops
THINK_VLM = os.getenv("THINK_VLM", "false").lower() == "true"
THINK_AGENT = os.getenv("THINK_AGENT", "false").lower() == "true"
THINK_LLM = os.getenv("THINK_LLM", "false").lower() == "true"

# Image preprocessing
IMAGE_MAX_DIM = int(os.getenv("IMAGE_MAX_DIM", "1024"))

# Routing & retrieval thresholds
ROUTE_MIN_CONFIDENCE = float(os.getenv("ROUTE_MIN_CONFIDENCE", "0.42"))
ROUTE_MIN_MARGIN = float(os.getenv("ROUTE_MIN_MARGIN", "0.05"))
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "5"))
RETRIEVAL_MIN_DENSE_SIM = float(os.getenv("RETRIEVAL_MIN_DENSE_SIM", "0.45"))
RETRIEVAL_STRONG_DENSE_SIM = float(os.getenv("RETRIEVAL_STRONG_DENSE_SIM", "0.62"))
MAX_AGENTIC_RETRIES = int(os.getenv("MAX_AGENTIC_RETRIES", "1"))

# Ingestion / chunking parameters
CHUNK_TARGET_CHARS = int(os.getenv("CHUNK_TARGET_CHARS", "1400"))
CHUNK_MAX_CHARS = int(os.getenv("CHUNK_MAX_CHARS", "2000"))
CHUNK_OVERLAP_CHARS = int(os.getenv("CHUNK_OVERLAP_CHARS", "200"))
OCR_DPI = int(os.getenv("OCR_DPI", "220"))


@dataclass(frozen=True)
class ManualSpec:
    manual_id: str
    filename: str
    device_name: str
    brand: str
    category: str
    aliases: List[str] = field(default_factory=list)
    visual_cues: str = ""
    key_components: List[str] = field(default_factory=list)
    enabled: bool = True
    force_ocr: bool = False  # Optional override; quality gate handles broken PDFs automatically

    @property
    def pdf_path(self) -> Path:
        return GUIDES_DIR / self.filename

    def profile_text(self) -> str:
        return (
            f"Device: {self.device_name}. Brand: {self.brand}. Category: {self.category}. "
            f"Aliases: {', '.join(self.aliases)}. "
            f"Visual appearance: {self.visual_cues}. "
            f"Key components: {', '.join(self.key_components)}."
        )


MANUAL_REGISTRY: List[ManualSpec] = [
    ManualSpec(
        manual_id="kitchenaid-mixer",
        filename="Kitchen Aid.pdf",
        device_name="KitchenAid Stand Mixer (Classic / Artisan / KSM150 / K45SS / K5SS)",
        brand="KitchenAid",
        category="kitchen stand mixer appliance",
        aliases=[
            "KitchenAid",
            "Kitchen Aid",
            "KitchenAid Stand Mixer",
            "KitchenAid Classic",
            "KitchenAid Artisan",
            "Artisan",
            "K45SS",
            "KSM90",
            "KSM150",
            "5KSM150",
            "KSM151",
            "KSM152",
            "KSM160",
            "K5SS",
        ],
        visual_cues=(
            "Countertop electric kitchen stand mixer with rounded metal motor head (tilt-head or bowl-lift), "
            "chrome trimband reading KitchenAid (Classic, Artisan, Ultra Power, or Heavy Duty — manual covers K45SS/KSM90/KSM150/5KSM150 Artisan and K5SS bowl-lift models), "
            "side speed control lever (OFF STIR 2 4 6 8 10), stainless steel mixing bowl, planetary agitator shaft "
            "with flat beater, dough hook or wire whisk, front attachment hub nose, rear end cover, base pedestal."
        ),
        key_components=[
            "planetary agitator shaft",
            "flat beater dough hook wire whisk",
            "mixing bowl and bowl screw cap",
            "speed control lever",
            "motor housing and rear end cover",
            "control board and phase control triac",
            "worm gear and bevel gearcase",
            "motor brushes and armature",
            "tilt-head pedestal and hinge pin",
            "beater-to-bowl height adjustment screw",
        ],
        enabled=True,
    ),
    ManualSpec(
        manual_id="mac-mini-m1-2020",
        filename="Mac Mini M1 2020.pdf",
        device_name="Apple Mac mini (M1, 2020)",
        brand="Apple",
        category="compact desktop computer",
        aliases=[
            "Mac mini",
            "Mac mini M1",
            "Mac mini 2020",
            "Apple Mac mini",
            "A2348",
            "macOS desktop",
        ],
        visual_cues=(
            "Flat square silver anodized aluminum compact desktop computer with rounded corners, "
            "black Apple logo on top, small white power LED on front, circular black plastic bottom cover "
            "reading Mac mini on underside, rear black I/O port strip with power button, figure-8 AC power inlet, "
            "Ethernet, two Thunderbolt/USB-C ports, HDMI, two USB-A ports, 3.5mm headphone jack."
        ),
        key_components=[
            "bottom cover",
            "antenna plate",
            "BR1632A coin battery",
            "cooling fan",
            "logic board",
            "internal power supply and AC inlet",
            "internal speaker",
            "input/output I/O wall",
            "aluminum housing",
        ],
        enabled=True,
    ),
    ManualSpec(
        manual_id="xbox-series-x",
        filename="Xbox Series X.pdf",
        device_name="Microsoft Xbox Series X Console",
        brand="Microsoft",
        category="video game console",
        aliases=[
            "Xbox Series X",
            "Microsoft Xbox",
            "Xbox Galaxy",
            "Xbox console",
            "Series X",
        ],
        visual_cues=(
            "Matte black rectangular vertical tower gaming console with concave top exhaust grill "
            "featuring circular holes and subtle green interior accent, circular black base stand foot, "
            "front optical disc drive slot with eject button, glowing Xbox power logo button, pair button, "
            "front USB-A port, rear ports with HDMI, two USB-A, Ethernet, Storage Expansion slot, figure-8 power inlet."
        ),
        key_components=[
            "rear enclosure",
            "base foot stand",
            "top cooling fan",
            "optical disc drive ODD",
            "front enclosure module",
            "accessory board",
            "power supply unit PSU",
            "network board",
            "motherboard core assembly",
        ],
        enabled=True,
    ),
    ManualSpec(
        manual_id="scarlett-solo-4g",
        filename="Scarlett Solo 4th gen.pdf",
        device_name="Focusrite Scarlett Solo 4th Gen Audio Interface",
        brand="Focusrite",
        category="USB audio interface",
        aliases=[
            "Scarlett Solo",
            "Scarlett Solo 4th Gen",
            "Focusrite Scarlett",
            "Focusrite",
            "USB audio interface",
        ],
        visual_cues=(
            "Compact brushed red anodized aluminum desktop USB audio interface with glossy black front panel: "
            "far-left 1/4-inch instrument/line input jack (Input 1) under knob 1 and Inst button, middle knob 2 with 48V/Air buttons "
            "and large Monitor Output knob, Direct Monitor button, far-right 1/4-inch headphone OUTPUT jack directly under small "
            "headphone volume knob beside the Scarlett Solo label; rear XLR microphone input, dual 1/4-inch speaker outputs, and USB-C port."
        ),
        key_components=[
            "preamp gain knob and gain halo",
            "48V phantom power button",
            "Inst instrument line input",
            "Air mode button",
            "Direct Monitor button",
            "headphone output",
            "XLR microphone input",
            "USB-C connection",
            "speaker line outputs",
            "Focusrite Control 2 software",
        ],
        enabled=True,
    ),
]


def get_active_manuals() -> List[ManualSpec]:
    """Return enabled manuals (can be filtered via ACTIVE_MANUALS env var, comma-separated)."""
    env_filter = os.getenv("ACTIVE_MANUALS", "").strip()
    if env_filter:
        allowed = {m.strip() for m in env_filter.split(",") if m.strip()}
        return [m for m in MANUAL_REGISTRY if m.manual_id in allowed]
    return [m for m in MANUAL_REGISTRY if m.enabled]


def get_manual_map() -> Dict[str, ManualSpec]:
    return {m.manual_id: m for m in get_active_manuals()}
