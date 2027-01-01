"""Render the manuscript panels directly from the recomputed measurement tables."""

from pathlib import Path
from tempfile import TemporaryDirectory

from reproduction.common import require

REFERENCE = Path(__file__).with_name("panels.txt")


def render(tables, out):
    import matplotlib as mpl

    mpl.use("Agg")
    from matplotlib import font_manager

    from . import fig02, fig06, fig07, fig08, fig09, fig10, fig11, fig12

    require(__debug__, "Run without -O to enable plot checks.")
    require(
        any(font.name == "Linux Libertine O" for font in font_manager.fontManager.ttflist),
        "Install Linux Libertine O for Figures 2 and 12. See REPRODUCING.md.",
    )
    expected = REFERENCE.read_text(encoding="utf-8").splitlines()
    require(len(set(expected)) == len(expected) == 21, "Expected 21 paper panels and legends")
    require(all(Path(name).name == name and name.endswith(".pdf") for name in expected), "Panel name")

    # Finish the complete set before replacing any earlier plots.
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)
        for module in (fig02, fig06, fig07, fig08, fig09, fig10, fig11, fig12):
            with mpl.rc_context():
                mpl.rcdefaults()
                module.draw(tables, stage)
        actual = {p.name for p in stage.iterdir() if p.is_file() and p.stat().st_size}
        require(actual == set(expected), "Unexpected or empty figure files")
        out.mkdir(exist_ok=True)
        for name in expected:
            (stage / name).replace(out / name)
    return [out / k for k in expected]
