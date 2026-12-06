"""
show.py  -  bring figures / PNGs up in windows (TkAgg on DISPLAY :1) with a clipboard copy:
press Ctrl+C in the window and the figure is copied to the X clipboard as a PNG (xclip), ready to paste into
Slack, a slide, a doc, ...

    python -m edes.utils.show file1.png [file2.png ...]       # PNG viewer (Ctrl+C copies the ORIGINAL file)

    from edes.utils.show import enable_copy, copy_png
    fig = plt.figure(); ...; enable_copy(fig); plt.show()      # Ctrl+C copies the rendered figure
    copy_png("/path/fig.png")                                  # copy a PNG directly, no window
"""
import os
import subprocess
import sys
import tempfile


def copy_png(path):
    """Put the PNG file ``path`` on the X clipboard (xclip keeps serving it in the background)."""
    with open(path, "rb") as f:
        subprocess.run(["xclip", "-selection", "clipboard", "-t", "image/png", "-i"], stdin=f, check=True,
                       env=dict(os.environ, DISPLAY=os.environ.get("DISPLAY", ":1")))


def enable_copy(fig, png=None, dpi=None):
    """Ctrl+C in ``fig``'s window copies it to the clipboard as PNG: the file ``png`` if given (full
    resolution of an image shown with imshow), else the figure rendered at ``dpi`` (default: its own)."""
    def on_key(ev):
        if ev.key not in ("ctrl+c", "cmd+c"):
            return
        if png:
            copy_png(png)
            src = os.path.basename(png)
        else:
            tmp = os.path.join(tempfile.gettempdir(), "fig_clipboard.png")
            fig.savefig(tmp, dpi=dpi or fig.dpi)
            copy_png(tmp)
            src = "figure"
        try:
            fig.canvas.manager.set_window_title(fig.canvas.manager.get_window_title().split("  [")[0]
                                                + "  [copied to clipboard]")
        except Exception:
            pass
        print("copied %s to the clipboard" % src, flush=True)
    fig.canvas.mpl_connect("key_press_event", on_key)
    return fig


def show_png(paths, block=True):
    """One window per PNG, title = file name; Ctrl+C copies that PNG."""
    import matplotlib
    if matplotlib.get_backend().lower() != "tkagg":
        matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    for p in ([paths] if isinstance(paths, str) else paths):
        im = plt.imread(p)
        h, w = im.shape[:2]
        fw = min(16.0, w / 120.0)
        fig = plt.figure(figsize=(fw, fw * h / w))
        fig.canvas.manager.set_window_title(os.path.basename(p) + "  (Ctrl+C = copy)")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(im)
        ax.axis("off")
        enable_copy(fig, png=p)
    plt.show(block=block)


if __name__ == "__main__":
    os.environ.setdefault("DISPLAY", ":1")
    show_png(sys.argv[1:])
