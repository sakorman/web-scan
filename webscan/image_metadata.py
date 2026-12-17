"""Keep a usable 35 mm focal-length prior and normalize ICC color profiles to sRGB."""

import io
import math

from PIL import Image, ImageCms

EXIF_IFD = 34665
FOCAL_LENGTH_35MM = 41989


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
