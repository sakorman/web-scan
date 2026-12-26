"""Keep a usable 35 mm focal-length prior and normalize ICC color profiles to sRGB."""

import io
import math

from PIL import Image, ImageCms

EXIF_IFD = 34665
MAKE = 271
MODEL = 272
FOCAL_LENGTH = 37386
FOCAL_LENGTH_35MM = 41989
LENS_MODEL = 42036


def _clean_text(value):
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")
    if not isinstance(value, str):
        return None
    text = value.replace("\x00", "").strip()
    return text or None


def _positive_float(value):
    try:
        if isinstance(value, (str, bytes, bool)):
            return None
        number = float(value)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None
    return round(number, 3) if math.isfinite(number) and number > 0 else None


def camera_exif_identity(image):
    """Return a non-PII camera body, lens, and focal-length tuple when complete."""
    try:
        source = image.getexif()
        exif_ifd = source.get_ifd(EXIF_IFD)
        make = _clean_text(source.get(MAKE))
        model = _clean_text(source.get(MODEL))
        lens_model = _clean_text(exif_ifd.get(LENS_MODEL, source.get(LENS_MODEL)))
        focal_35 = focal_length_35mm(image)
        focal_mm = _positive_float(exif_ifd.get(FOCAL_LENGTH, source.get(FOCAL_LENGTH)))
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    if not (make or model) or (focal_35 is None and focal_mm is None):
        return None
    identity = {}
    if make:
        identity["make"] = make
    if model:
        identity["model"] = model
    if lens_model:
        identity["lens_model"] = lens_model
    if focal_35 is not None:
        identity["focal_length_35mm"] = focal_35
    if focal_mm is not None:
        identity["focal_length_mm"] = focal_mm
    return identity


def focal_length_35mm(image):
    """Read one valid, integer 35 mm-equivalent focal-length hint if available."""
    try:
        source = image.getexif()
        value = source.get_ifd(EXIF_IFD).get(
            FOCAL_LENGTH_35MM, source.get(FOCAL_LENGTH_35MM)
        )
        if isinstance(value, (str, bytes, bool)):
            return None
        focal = float(value)
        # This EXIF field is an unsigned SHORT; zero means unknown.
        if (
            not math.isfinite(focal)
            or not focal.is_integer()
            or not 1 <= focal <= 65535
        ):
            return None
    except (
        AttributeError,
        OSError,
        TypeError,
        ValueError,
        ZeroDivisionError,
        OverflowError,
    ):
        return None
    return int(focal)


def focal_length_exif(image):
    """Return a fresh EXIF block containing only a valid equivalent focal length."""
    focal = focal_length_35mm(image)
    if focal is None:
        return b""
    result = Image.Exif()
    result[EXIF_IFD] = {FOCAL_LENGTH_35MM: focal}
    return result.tobytes()


def convert_to_srgb(image, icc_profile):
    """Convert an image with an embedded ICC profile to sRGB; fall back to RGB on invalid profiles."""
    if not icc_profile:
        return image.convert("RGB") if image.mode != "RGB" else image
    try:
        src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_profile))
        dst_profile = ImageCms.createProfile("sRGB")
        source = image
        if source.mode in ("P", "PA"):
            source = source.convert(
                "RGBA" if "transparency" in source.info or source.mode == "PA" else "RGB"
            )
        elif source.mode == "LA":
            source = source.convert("RGBA")
        elif source.mode not in ("RGB", "RGBA", "L", "CMYK"):
            source = source.convert("RGB")
        return ImageCms.profileToProfile(
            source, src_profile, dst_profile, outputMode="RGB"
        )
    except (ImageCms.PyCMSError, OSError, TypeError, ValueError):
        return image.convert("RGB") if image.mode != "RGB" else image
