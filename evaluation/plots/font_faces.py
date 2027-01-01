"""Use TrueType outlines for Matplotlib's embedded FontFile2 with unchanged Libertine widths."""

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.font_manager as fm
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable


def install():
    scratch = TemporaryDirectory(prefix="panel12-")
    face = "Figure Twelve Serif"
    for group, name in (("normal", "Regular"), ("bold", "Bold")):
        src = fm.findfont(
            fm.FontProperties(family="Linux Libertine O", weight=group), fallback_to_default=False
        )
        font = TTFont(src, recalcTimestamp=False)
        old = font.getGlyphSet()
        glyf = newTable("glyf")
        glyf.glyphOrder = font.getGlyphOrder()
        glyf.glyphs = {}
        for g in glyf.glyphOrder:
            pen = TTGlyphPen(old)
            old[g].draw(Cu2QuPen(pen, 0.65, reverse_direction=True))
            glyf[g] = pen.glyph()
        del font["CFF "]
        if "FFTM" in font:
            del font["FFTM"]
        font.sfntVersion = "\x00\x01\x00\x00"
        font["glyf"] = glyf
        font["loca"] = newTable("loca")
        m = font["maxp"]
        m.tableVersion = 0x10000
        for k in (
            "maxZones",
            "maxTwilightPoints",
            "maxStorage",
            "maxFunctionDefs",
            "maxInstructionDefs",
            "maxStackElements",
            "maxSizeOfInstructions",
        ):
            setattr(m, k, int(k == "maxZones"))
        font["post"].formatType = 3.0
        font["head"].glyphDataFormat = 0
        font["head"].indexToLocFormat = 0
        names = {
            1: face,
            2: name,
            3: face + " " + name,
            4: face + " " + name,
            6: face.replace(" ", "") + "-" + name,
            16: face,
            17: name,
        }
        for a in list(font["name"].names):
            if a.nameID in names:
                font["name"].setName(names[a.nameID], a.nameID, a.platformID, a.platEncID, a.langID)
        dest = Path(scratch.name) / (group + ".ttf")
        font.save(dest)
        fm.fontManager.addfont(dest)
    return scratch, face
