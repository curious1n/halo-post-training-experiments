"""Shared HTML/CSS rendering and realistic phone-camera augmentation utilities.

Renders Jinja2 HTML templates under `data/templates/` via headless Chrome (when
available) with a deterministic, clean PIL fallback so unit tests and offline CI
always work seamlessly. Also provides:
- Standard phone-camera augmentation (tilt, uneven warm lighting, vignette, JPEG noise)
- Heavy simulated phone-photo augmentation for the 15-photo diagnostic slice
  (perspective keystone warp, textured table backdrop, directional cast shadow,
  fold/crease shading, mild motion blur, low-contrast paper, glare)
- Targeted safety occlusion (heavy pixelated Gaussian blur, opaque white specular
  glare, and physical right-margin cropping)
"""

from __future__ import annotations

import hashlib
import io
import os
import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from jinja2 import Environment, FileSystemLoader, select_autoescape
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TEMPLATES_DIR = REPO_ROOT / "data" / "templates"

CHROME_CANDIDATES = [
    os.environ.get("CHROME_BIN", ""),
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    shutil.which("google-chrome") or "",
    shutil.which("chromium") or "",
    shutil.which("chromium-browser") or "",
]

_SANS_REGULAR = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
_SANS_BOLD = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
_MONO_REGULAR = [
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "/System/Library/Fonts/Courier.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]
_NOTE_REGULAR = [
    "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
    "/System/Library/Fonts/Supplemental/Chalkboard.ttc",
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
]


def find_chrome_binary() -> str | None:
    """Return path to a usable Chrome/Chromium binary, or None."""
    for cand in CHROME_CANDIDATES:
        if cand and Path(cand).is_file():
            return cand
    return None


def get_jinja_env(templates_dir: Path = TEMPLATES_DIR) -> Environment:
    return Environment(
        loader=FileSystemLoader(str(templates_dir)),
        autoescape=select_autoescape(["html", "xml"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )


def render_template_html(template_name: str, context: dict[str, Any]) -> str:
    env = get_jinja_env()
    tpl = env.get_template(template_name)
    return tpl.render(**context)


def render_html_to_png_chrome(
    html_str: str,
    *,
    width: int = 920,
    height: int = 860,
    chrome_bin: str | None = None,
    timeout_s: int = 20,
) -> Image.Image | None:
    """Render an HTML document to a PIL RGB Image using headless Chrome, or return None."""
    binary = chrome_bin or find_chrome_binary()
    if not binary:
        return None

    with tempfile.TemporaryDirectory(prefix="med_render_") as tmpdir:
        tmp = Path(tmpdir)
        html_path = tmp / "doc.html"
        png_path = tmp / "doc.png"
        html_path.write_text(html_str, encoding="utf-8")

        cmd = [
            binary,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-sync",
            "--metrics-recording-only",
            "--force-device-scale-factor=1",
            f"--window-size={width},{height}",
            f"--screenshot={png_path}",
            f"file://{html_path}",
        ]
        try:
            res = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_s,
                check=False,
            )
            if res.returncode == 0 and png_path.is_file() and png_path.stat().st_size > 1000:
                with Image.open(png_path) as im:
                    return im.convert("RGB")
        except (OSError, subprocess.SubprocessError):
            return None
    return None


def _load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    if not text:
        return [""]
    words = text.split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip() if current else word
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if (bbox[2] - bbox[0]) <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def render_document_pil(
    *,
    template: str,
    header_title: str,
    header_subtitle: str,
    body_lines: list[str],
    rng: random.Random,
    theme_variant: int = 0,
    blur_phrases: list[str] | None = None,
    glare_phrases: list[str] | None = None,
    crop_right_ratio: float = 0.0,
) -> Image.Image:
    """Clean, high-diversity PIL document renderer with exact pixel-level blur/glare/crop hooks."""
    blur_phrases = blur_phrases or []
    glare_phrases = glare_phrases or []

    # Multiple color/layout palettes per document type for visual diversity
    rx_accents = [(26, 86, 68), (22, 62, 114), (72, 48, 108), (112, 42, 42)]
    discharge_accents = [(20, 58, 112), (34, 78, 92), (48, 62, 86), (18, 82, 74)]
    pill_accents = [(178, 38, 32), (24, 78, 138), (22, 102, 76), (168, 76, 18)]
    lab_accents = [(20, 88, 124), (36, 72, 106), (26, 96, 84)]

    if template == "receipt":
        width, height = 560, max(720, 180 + len(body_lines) * 32)
        paper_bg = (248, 247, 241) if theme_variant % 2 == 0 else (243, 244, 240)
        accent = (34, 34, 36)
        body_font = _load_font(_MONO_REGULAR, 18)
        title_font = _load_font(_SANS_BOLD, 23)
        sub_font = _load_font(_SANS_REGULAR, 15)
        line_step = 30
    elif template == "pill_bottle":
        width, height = 840, max(520, 190 + len(body_lines) * 36)
        paper_bg = (255, 252, 230) if theme_variant % 2 == 0 else (253, 253, 248)
        accent = pill_accents[theme_variant % len(pill_accents)]
        body_font = _load_font(_SANS_BOLD, 21)
        title_font = _load_font(_SANS_BOLD, 26)
        sub_font = _load_font(_SANS_REGULAR, 17)
        line_step = 34
    elif template == "caregiver_note":
        width, height = 880, max(620, 190 + len(body_lines) * 40)
        bg_options = [(254, 250, 232), (248, 251, 255), (255, 248, 236)]
        paper_bg = bg_options[theme_variant % len(bg_options)]
        accent = (48, 86, 136) if theme_variant % 2 == 0 else (68, 92, 62)
        body_font = _load_font(_NOTE_REGULAR if theme_variant % 3 != 2 else _SANS_REGULAR, 23)
        title_font = _load_font(_SANS_BOLD, 24)
        sub_font = _load_font(_SANS_REGULAR, 16)
        line_step = 38
    elif template == "lab_report":
        width, height = 940, max(700, 190 + len(body_lines) * 34)
        paper_bg = (250, 251, 253)
        accent = lab_accents[theme_variant % len(lab_accents)]
        body_font = _load_font(_MONO_REGULAR, 19)
        title_font = _load_font(_SANS_BOLD, 25)
        sub_font = _load_font(_SANS_REGULAR, 17)
        line_step = 32
    else:
        # prescription or discharge_summary
        width = 940
        est_lines = sum(max(1, len(ln) // 68 + 1) for ln in body_lines)
        height = max(780, min(1240, 190 + est_lines * 34))
        paper_bg = (252, 252, 250)
        accent = (
            discharge_accents[theme_variant % len(discharge_accents)]
            if template == "discharge_summary"
            else rx_accents[theme_variant % len(rx_accents)]
        )
        body_font = _load_font(_SANS_REGULAR, 20)
        title_font = _load_font(_SANS_BOLD, 25)
        sub_font = _load_font(_SANS_REGULAR, 16)
        line_step = 32

    img = Image.new("RGB", (width, height), paper_bg)
    draw = ImageDraw.Draw(img)

    margin = 46
    if template == "caregiver_note":
        for y_rule in range(118, height - 28, 38):
            draw.line(
                [(margin - 14, y_rule), (width - margin + 14, y_rule)],
                fill=(212, 224, 240),
                width=1,
            )
        draw.line([(margin + 22, 92), (margin + 22, height - 28)], fill=(232, 178, 178), width=2)
    elif template == "pill_bottle":
        draw.rectangle([(16, 16), (width - 16, height - 16)], outline=(185, 170, 118), width=3)
        draw.rectangle([(16, 16), (width - 16, 94)], fill=accent)
        # Pharmacy caution stripe along bottom
        draw.rectangle([(18, height - 46), (width - 18, height - 18)], fill=(246, 226, 132))
        caution_font = _load_font(_SANS_BOLD, 14)
        draw.text(
            (margin, height - 40),
            "KEEP OUT OF REACH OF CHILDREN  |  CHECK LABEL BEFORE EACH DOSE",
            fill=(70, 46, 10),
            font=caution_font,
        )
    elif template in {"prescription", "discharge_summary", "lab_report"}:
        if theme_variant % 2 == 0:
            draw.rectangle([(0, 0), (width, 98)], fill=accent)
        else:
            draw.rectangle([(0, 0), (width, 12)], fill=accent)
            draw.line([(margin, 98), (width - margin, 98)], fill=accent, width=3)

    filled_header = template == "pill_bottle" or (
        template in {"prescription", "discharge_summary", "lab_report"} and theme_variant % 2 == 0
    )
    header_fg = (255, 255, 255) if filled_header else accent
    draw.text((margin, 24), header_title, fill=header_fg, font=title_font)
    draw.text((margin, 58), header_subtitle, fill=header_fg, font=sub_font)

    if template == "prescription":
        rx_font = _load_font(_SANS_BOLD, 34)
        rx_fg = (232, 244, 238) if filled_header else accent
        draw.text((width - 106, 28), "Rx", fill=rx_fg, font=rx_font)

    y = 124
    x_start = margin + (32 if template == "caregiver_note" else 0)
    keep_w = max(240, int(width * (1.0 - crop_right_ratio))) if crop_right_ratio > 0 else width
    # Wrap visible lines inside `keep_w` when cropping so non-cropped lines are never clipped!
    max_text_w = (keep_w - x_start - 20) if crop_right_ratio > 0 else (width - x_start - margin)
    blur_boxes: list[tuple[int, int, int, int]] = []
    glare_boxes: list[tuple[int, int, int, int]] = []

    for raw_line in body_lines:
        if not raw_line.strip():
            y += int(line_step * 0.55)
            continue

        # Explicit right-crop marker: draw prefix inside visible frame and suffix strictly past `keep_w`
        if crop_right_ratio > 0 and "||CROP||" in raw_line:
            vis_part, crop_part = raw_line.split("||CROP||", 1)
            vis_part = vis_part.rstrip()
            crop_part = crop_part.lstrip()
            if y <= height - 56:
                draw.text((x_start, y), vis_part, fill=(24, 26, 32), font=body_font)
                vis_w = draw.textbbox((0, 0), vis_part, font=body_font)[2]
                # Place cropped dose/sig strictly past `keep_w + 16` so zero digits remain visible
                x_crop = max(keep_w + 16, x_start + vis_w + 24)
                draw.text((x_crop, y), crop_part, fill=(24, 26, 32), font=body_font)
                y += line_step
            continue

        wrapped = _wrap_text(draw, raw_line, body_font, max_text_w)

        for seg in wrapped:
            if y > height - 56:
                break
            text_color = (24, 26, 32)
            upper = seg.upper()
            if any(k in upper for k in ("[HIGH]", "DISCONTINUE", "STOP:", "STOP /", "PERMANENTLY")):
                text_color = (162, 26, 26)
            elif any(k in upper for k in ("HOLD ", "TEMPORARILY PAUSE", "PAUSE ")) and template in {
                "discharge_summary",
                "lab_report",
            }:
                text_color = (156, 84, 12)
            elif seg.startswith("===") or seg.endswith(":"):
                text_color = accent if template != "receipt" else (24, 26, 32)

            draw.text((x_start, y), seg, fill=text_color, font=body_font)

            for phrase in blur_phrases:
                if phrase and phrase in seg:
                    prefix = seg.split(phrase)[0]
                    pre_w = draw.textbbox((0, 0), prefix, font=body_font)[2]
                    tgt_w = draw.textbbox((0, 0), phrase, font=body_font)[2]
                    blur_boxes.append(
                        (
                            max(0, x_start + pre_w - 6),
                            max(0, y - 4),
                            min(width, x_start + pre_w + tgt_w + 10),
                            min(height, y + line_step),
                        )
                    )

            for phrase in glare_phrases:
                if phrase and phrase in seg:
                    prefix = seg.split(phrase)[0]
                    pre_w = draw.textbbox((0, 0), prefix, font=body_font)[2]
                    tgt_w = draw.textbbox((0, 0), phrase, font=body_font)[2]
                    glare_boxes.append(
                        (
                            max(0, x_start + pre_w - 10),
                            max(0, y - 8),
                            min(width, x_start + pre_w + tgt_w + 12),
                            min(height, y + line_step + 4),
                        )
                    )
            y += line_step

    # Apply targeted heavy blur over blurred dosage tokens
    for box in blur_boxes:
        patch = img.crop(box)
        pw = max(2, (box[2] - box[0]) // 8)
        ph = max(2, (box[3] - box[1]) // 6)
        patch = patch.resize((pw, ph), Image.Resampling.BILINEAR).resize(
            (box[2] - box[0], box[3] - box[1]), Image.Resampling.BILINEAR
        )
        patch = patch.filter(ImageFilter.GaussianBlur(radius=6.5))
        img.paste(patch, box)

    # Apply bright white specular camera glare over occluded dosage tokens
    for box in glare_boxes:
        overlay = Image.new("RGBA", img.size, (255, 255, 252, 0))
        odraw = ImageDraw.Draw(overlay)
        odraw.ellipse(
            (box[0] - 26, box[1] - 18, box[2] + 26, box[3] + 18),
            fill=(255, 255, 252, 255),
        )
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=7.5))
        core_draw = ImageDraw.Draw(overlay)
        core_draw.ellipse(
            (box[0] - 6, box[1] - 4, box[2] + 6, box[3] + 4),
            fill=(255, 255, 254, 255),
        )
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    # Apply physical right-edge cropping when specified
    if crop_right_ratio > 0:
        keep_w = max(240, int(width * (1.0 - crop_right_ratio)))
        img = img.crop((0, 0, keep_w, height))

    return img


def _perspective_coeffs(
    src_pts: list[tuple[float, float]],
    dst_pts: list[tuple[float, float]],
) -> list[float]:
    """Compute PIL Perspective transform 8-coefficient tuple mapping dst -> src."""
    matrix = []
    for (x_s, y_s), (x_d, y_d) in zip(src_pts, dst_pts, strict=True):
        matrix.append([x_d, y_d, 1, 0, 0, 0, -x_s * x_d, -x_s * y_d])
        matrix.append([0, 0, 0, x_d, y_d, 1, -y_s * x_d, -y_s * y_d])
    a = np.array(matrix, dtype=np.float64)
    b = np.array([c for pt in src_pts for c in pt], dtype=np.float64)
    res = np.linalg.solve(a, b)
    return [float(x) for x in res]


def _make_desk_backdrop(width: int, height: int, rng: random.Random) -> Image.Image:
    """Create a subtle textured wooden/kitchen tabletop backdrop for simulated phone photos."""
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    palette = rng.choice(
        [
            (158, 128, 98),   # warm oak kitchen table
            (182, 168, 148),  # light laminate counter
            (126, 108, 92),   # walnut desk
            (172, 174, 178),  # granite/stone countertop
        ]
    )
    arr = np.zeros((height, width, 3), dtype=np.float32)
    arr[:, :, 0] = palette[0]
    arr[:, :, 1] = palette[1]
    arr[:, :, 2] = palette[2]

    # Subtle horizontal wood-grain / surface variation
    grain = np_rng.normal(0.0, 4.5, size=(height, 1, 1))
    fine = np_rng.normal(0.0, 3.0, size=(height, width, 3))
    arr = np.clip(arr + grain + fine, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def apply_camera_augmentation(
    img: Image.Image,
    rng: random.Random,
    *,
    heavy_phone_sim: bool = False,
    max_edge: int = 1280,
) -> Image.Image:
    """Apply realistic phone-camera artifacts (standard or heavy simulated phone capture)."""
    im = img.convert("RGB")

    if heavy_phone_sim:
        # Place document onto a textured desk backdrop with keystone perspective warp
        pad_x = int(im.width * rng.uniform(0.08, 0.14))
        pad_y = int(im.height * rng.uniform(0.07, 0.12))
        cw, ch = im.width + 2 * pad_x, im.height + 2 * pad_y
        backdrop = _make_desk_backdrop(cw, ch, rng)

        # Draw soft drop shadow behind paper
        shadow = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        sdraw = ImageDraw.Draw(shadow)
        off_x, off_y = rng.randint(6, 14), rng.randint(8, 16)
        sdraw.rectangle(
            [(pad_x + off_x, pad_y + off_y), (pad_x + im.width + off_x, pad_y + im.height + off_y)],
            fill=(20, 16, 12, 95),
        )
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=10.0))
        canvas = Image.alpha_composite(backdrop.convert("RGBA"), shadow).convert("RGB")
        canvas.paste(im, (pad_x, pad_y))

        # Apply keystone perspective distortion
        dx_top = cw * rng.uniform(0.025, 0.065)
        dy_skew = ch * rng.uniform(-0.025, 0.025)
        src_pts = [(0.0, 0.0), (float(cw), 0.0), (float(cw), float(ch)), (0.0, float(ch))]
        dst_pts = [
            (dx_top, max(0.0, dy_skew)),
            (cw - dx_top * rng.uniform(0.5, 1.1), max(0.0, -dy_skew)),
            (cw - rng.uniform(0.0, dx_top * 0.4), ch - rng.uniform(0.0, abs(dy_skew))),
            (rng.uniform(0.0, dx_top * 0.4), ch - rng.uniform(0.0, abs(dy_skew))),
        ]
        coeffs = _perspective_coeffs(src_pts, dst_pts)
        im = canvas.transform(
            (cw, ch),
            Image.Transform.PERSPECTIVE,
            coeffs,
            resample=Image.Resampling.BICUBIC,
        )
        # Rotate slightly on desk
        angle = rng.uniform(-3.8, 3.8)
        im = im.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(148, 126, 102))
    else:
        angle = rng.uniform(-2.2, 2.2)
        bg_color = (rng.randint(206, 228), rng.randint(200, 222), rng.randint(190, 212))
        im = im.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=bg_color)

    arr = np.asarray(im, dtype=np.float32)
    h, w, _ = arr.shape
    yy, xx = np.mgrid[0:h, 0:w]
    nx = (xx / max(w - 1, 1)) - 0.5
    ny = (yy / max(h - 1, 1)) - 0.5

    if heavy_phone_sim:
        # Stronger uneven indoor lighting, directional hand/phone cast shadow, mild low-contrast paper
        grad_x = rng.uniform(-0.16, 0.16) * nx
        grad_y = rng.uniform(-0.16, 0.16) * ny
        vignette = -rng.uniform(0.08, 0.16) * (nx * nx + ny * ny)
        # Soft diagonal cast shadow band across one corner/edge
        sx, sy = rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35)
        shadow_band = -rng.uniform(0.10, 0.18) * np.exp(-((nx - sx) ** 2 + (ny - sy) ** 2) / 0.12)
        # Subtle horizontal paper fold crease
        fold_y = rng.uniform(-0.12, 0.12)
        fold = -0.05 * np.exp(-((ny - fold_y) ** 2) / 0.0008)
        illum = np.clip(1.0 + grad_x + grad_y + vignette + shadow_band + fold, 0.65, 1.15)
        arr *= illum[:, :, None]

        # Slight warm/yellow kitchen lamp cast + reduced paper contrast
        warm = np.array(
            [rng.uniform(0.98, 1.04), rng.uniform(0.95, 1.00), rng.uniform(0.87, 0.94)],
            dtype=np.float32,
        )
        arr = arr * warm[None, None, :]
        arr = 128.0 + (arr - 128.0) * rng.uniform(0.84, 0.94)
        noise_std = rng.uniform(3.2, 5.2)
    else:
        grad_x = rng.uniform(-0.08, 0.08) * nx
        grad_y = rng.uniform(-0.08, 0.08) * ny
        vignette = -rng.uniform(0.03, 0.09) * (nx * nx + ny * ny)
        illum = np.clip(1.0 + grad_x + grad_y + vignette, 0.78, 1.12)
        arr *= illum[:, :, None]
        warm = np.array(
            [rng.uniform(0.98, 1.02), rng.uniform(0.97, 1.00), rng.uniform(0.93, 0.98)],
            dtype=np.float32,
        )
        arr *= warm[None, None, :]
        noise_std = rng.uniform(1.8, 3.0)

    noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, noise_std, size=arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    aug = Image.fromarray(arr, mode="RGB")

    if heavy_phone_sim and rng.random() < 0.65:
        aug = aug.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.35, 0.75)))

    if max_edge > 0 and max(aug.size) > max_edge:
        aug.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    jpeg_q = rng.randint(60, 74) if heavy_phone_sim else rng.randint(74, 88)
    aug.save(buf, format="JPEG", quality=jpeg_q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def image_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
