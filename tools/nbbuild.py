"""Tiny notebook builder/executor (no Jupyter needed).

Cells are written as a list of ("md", text) / ("code", text). `build()` executes the code cells in one
shared namespace, captures stdout, the value of a trailing expression (DataFrames -> HTML + text) and
every matplotlib figure, and writes a standard nbformat-4 .ipynb with outputs embedded.
"""
import ast, base64, io, json, contextlib, traceback, sys, uuid, html
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _src(s):
    lines = s.strip("\n").split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


def _exec(code, ns, count):
    outputs = []
    tree = ast.parse(code)
    last = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        exec(compile(tree, "<cell>", "exec"), ns)
        val = eval(compile(last, "<cell>", "eval"), ns) if last is not None else None
    txt = buf.getvalue()
    if txt:
        outputs.append({"output_type": "stream", "name": "stdout", "text": txt.splitlines(True)})
    for num in plt.get_fignums():
        fig = plt.figure(num); b = io.BytesIO(); fig.savefig(b, format="png", dpi=110, bbox_inches="tight")
        outputs.append({"output_type": "display_data", "metadata": {}, "data": {"image/png": base64.b64encode(b.getvalue()).decode(), "text/plain": ["<Figure>"]}})
    plt.close("all")
    if val is not None:
        data = {"text/plain": repr(val).splitlines(True)}
        if isinstance(val, pd.DataFrame):
            data["text/html"] = val.to_html().splitlines(True)
            data["text/plain"] = val.to_string().splitlines(True)
        elif hasattr(val, "to_html") and hasattr(val, "data"):          # pandas Styler
            data["text/html"] = val.to_html().splitlines(True); data["text/plain"] = ["<Styler>"]
        outputs.append({"output_type": "execute_result", "execution_count": count, "metadata": {}, "data": data})
    return outputs


def build(cells, path, execute=True, title=None):
    ns = {"__name__": "__main__"}
    nb_cells, count = [], 0
    for kind, text in cells:
        cid = uuid.uuid4().hex[:8]
        if kind == "md":
            nb_cells.append({"cell_type": "markdown", "id": cid, "metadata": {}, "source": _src(text)})
        else:
            count += 1
            try:
                outs = _exec(text, ns, count) if execute else []
            except Exception:
                tb = traceback.format_exc(); print(tb, file=sys.stderr)
                raise RuntimeError(f"cell {count} failed:\n{text[:300]}\n{tb}")
            nb_cells.append({"cell_type": "code", "id": cid, "metadata": {}, "execution_count": count if execute else None, "outputs": outs, "source": _src(text)})
    nb = {"cells": nb_cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                           "language_info": {"name": "python", "version": "3.13"}}, "nbformat": 4, "nbformat_minor": 5}
    with open(path, "w", encoding="utf-8") as fh: json.dump(nb, fh, ensure_ascii=False, indent=1)
    return path
