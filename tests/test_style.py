import re
import subprocess
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pytest

MM = 25.4
STYLE = "bixverse_plots.nature"


def test_nature_style() -> None:
    with plt.style.context(STYLE):
        rc = matplotlib.rcParams
        assert rc["pdf.fonttype"] == 42 and rc["svg.fonttype"] == "none"
        assert rc["font.size"] == 7 and rc["xtick.labelsize"] == 6
        assert rc["axes.linewidth"] == 0.5 and rc["savefig.dpi"] == 450
        assert rc["savefig.bbox"] is None
        assert rc["axes.prop_cycle"].by_key()["color"][0].lstrip("#") == "E69F00"


def test_single_column_width(tmp_path: Path) -> None:
    with plt.style.context(STYLE):
        fig, _ = plt.subplots(figsize=(89 / MM, 60 / MM))
        fig.savefig(tmp_path / "a.pdf")
    box = re.search(rb"/MediaBox \[ 0 0 ([\d.]+)", (tmp_path / "a.pdf").read_bytes())
    assert box is not None
    assert float(box[1]) == pytest.approx(89 / MM * 72, abs=0.1)


def test_import_leaves_rcparams_alone() -> None:
    code = (
        "import matplotlib as m; before = dict(m.rcParams); "
        "import bixverse_plots; assert before == dict(m.rcParams)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_maths_is_set_in_the_text_font(tmp_path: Path) -> None:
    """A journal wants one typeface; `log2` labels must not bring a second."""
    faces = []
    for label in ("log fold change", r"$\log_{2}$ fold change, FC $\geq$ 1"):
        with plt.style.context(STYLE):
            figure = plt.figure()
            figure.text(0.1, 0.5, label)
            figure.savefig(tmp_path / "a.pdf")
        pdf = (tmp_path / "a.pdf").read_bytes()
        faces.append(set(re.findall(rb"/BaseFont /(?:\w{6}\+)?([\w-]+)", pdf)))
    assert faces[1] == faces[0]


def test_maths_asks_for_no_font_that_is_not_there(tmp_path: Path) -> None:
    code = (
        "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt\n"
        "import bixverse_plots\n"
        f"with plt.style.context('{STYLE}'):\n"
        "    f = plt.figure(); f.text(0.5, 0.5, r'$\\log_2$')\n"
        f"    f.savefig(r'{tmp_path / 'a.pdf'}')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
    assert "cursive" not in done.stderr
