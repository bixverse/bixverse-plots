"""Draw the documentation figures: every python block of a page runs as shown.

A block that ends in a plot shows it, as a notebook does: it is saved as the next
picture of the page. Run with `uv run --all-extras --group docs python
dev/figures.py`, and name pages (embeddings, first_plot, ...) to run only those.
"""

import ast
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib
from PIL import Image

matplotlib.use("Agg")

import bixverse_plots as bp

DOCS = Path(__file__).parents[1].resolve() / "docs"
IMG = DOCS / "img"
PAGES = {
    p.stem: p
    for p in [
        *sorted(DOCS.glob("learn/*.md")),
        *sorted(DOCS.glob("plots/*.md")),
        DOCS / "panels.md",
    ]
}
BLOCK = re.compile(
    r"^```python\n(?P<code>.*?)^```|^!\[.*?\]\((?:\.\./)?img/(?P<picture>\S+?)\)",
    re.MULTILINE | re.DOTALL,
)

SIZE = re.compile(
    r"(?P<start>\]\((?:\.\./)?img/(?P<picture>\w+\.png)\)"
    r'\{ width="(?P<width>\d+)")[^}]*\}'
)


def run(code: str, page: str, space: dict) -> object:
    """Run a block. Returns the value of its last line, if that is an expression."""
    tree = ast.parse(code)
    if not isinstance(last := tree.body[-1], ast.Expr):
        exec(compile(tree, page, "exec"), space)
        return None
    tree.body.pop()
    exec(compile(tree, page, "exec"), space)
    return eval(compile(ast.Expression(last.value), page, "eval"), space)


def size(page: Path) -> None:
    """Write the height of every picture, so that a page does not jump as it loads."""

    def sized(found: re.Match) -> str:
        with Image.open(IMG / found["picture"]) as picture:
            height = round(int(found["width"]) * picture.height / picture.width)
        return f'{found["start"]} height="{height}" }}'

    page.write_text(SIZE.sub(sized, page.read_text()))


if __name__ == "__main__":
    IMG.mkdir(exist_ok=True)
    for name in sys.argv[1:] or PAGES:
        space: dict = {}
        shown = None
        with tempfile.TemporaryDirectory() as folder:
            os.chdir(folder)  # a page may save files and a data store of its own
            for found in BLOCK.finditer(PAGES[name].read_text()):
                if found["code"]:
                    shown = run(found["code"], str(PAGES[name]), space)
                elif isinstance(shown, bp.Plot):
                    shown.save(IMG / found["picture"], dpi=200)
                    shown = None
            for picture in Path().glob("*.png"):
                if f"img/{picture})" in PAGES[name].read_text():
                    shutil.move(picture, IMG / picture)
            os.chdir(DOCS)
        size(PAGES[name])
        print(name)
    size(DOCS / "index.md")
