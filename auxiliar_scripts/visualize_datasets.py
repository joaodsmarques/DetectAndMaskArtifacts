# ============================================================================
# Interactive dataset viewer for Jupyter (VSCode) - image | mask | overlay
#
# Paste this into a notebook cell (or `%run dataset_viewer.py`) and run it.
#   - Choose the dataset in the dropdown
#   - Click inside the "Command" box once and press Enter to go to the next image:
#         Enter (empty)  -> next
#         p  or  -       -> previous
#         123            -> go to index 123
#         some_text      -> next file whose name contains "some_text" (e.g. "Edit_" -> next marked)
#         e              -> mark / unmark the current pair for editing: renames the tile AND the
#                           mask on disk to "Edit_<name>" (or removes the prefix if already there).
#                           The CSV is NOT changed: rename the files back to the original name
#                           (press "e" again) after editing. While a pair has the "Edit_" prefix
#                           the viewer still finds it, but training will not (file not found).
#   - Or use the Prev / Next buttons and the index slider
# Mask values that are not in the class table are shown in magenta (useful to find bad masks).
# ============================================================================

import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import ipywidgets as widgets
import numpy as np
import pandas as pd
from IPython.display import display

DATASETS_ROOT = "/mnt/l/Inesc-ID/JH backup/datasets"

# Raw mask value -> (class name, RGB color). These are the values stored in the PNG masks.
ARTIFACT_CLASSES = {
    0: ("Unlabeled (= Background)", (120, 120, 120)),
    1: ("Tissue", (60, 180, 75)),
    2: ("Fold", (230, 25, 75)),
    3: ("DarkSpot / ForeignObject", (255, 225, 25)),
    4: ("PenMarker", (0, 130, 200)),
    5: ("Edge / AirBubble", (245, 130, 48)),
    6: ("OutOfFocus", (145, 30, 180)),
    7: ("Background", (200, 200, 200)),
}
INTERPOLAI_CLASSES = {
    1: ("Islet", (230, 25, 75)),
    2: ("Epithelium", (60, 180, 75)),
    3: ("SmoothMuscle", (255, 225, 25)),
    4: ("Fat", (0, 130, 200)),
    5: ("Acinus", (245, 130, 48)),
    6: ("ECM", (145, 30, 180)),
    7: ("Background (black, white, noise)", (200, 200, 200)),
    8: ("PanIN", (70, 240, 240)),
}
TARGET_CLASSES = {
    0: ("Background", (200, 200, 200)),
    1: ("Tissue", (60, 180, 75)),
    2: ("Target", (230, 25, 75)),
}

# name -> (csv, class table, raw background values)
DATASETS = {
    "artifact (mixed_quality)": (
        "/mnt/l/Inesc-ID/JH backup/datasets/tcga_artifact_dataset/mixed_quality_dataset/tcga_mixed_quality.csv",
        ARTIFACT_CLASSES, [0, 7]),
    "interpolai (training_data)": (
        "/mnt/l/Inesc-ID/JH backup/datasets/JH_interpolAI/training_data/interpolAI_training_1000x1000.csv",
        INTERPOLAI_CLASSES, [7]),
    "interpolai (test_data)": (
        "/mnt/l/Inesc-ID/JH backup/datasets/JH_interpolAI/test_data/interpolAI_test_1000x1000.csv",
        INTERPOLAI_CLASSES, [7]),
}
DATASETS = {k: v for k, v in DATASETS.items() if os.path.exists(os.path.join(DATASETS_ROOT, v[0]))}


EDIT_PREFIX = "Edit_"


def _edit_path(path):
    """Path of the file with the Edit_ prefix (path = original name, as in the CSV)."""
    folder, name = os.path.split(path)
    return os.path.join(folder, EDIT_PREFIX + name)


def _resolve(path):
    """Current location of a CSV path: original name, or the Edit_ name if it was marked."""
    if not os.path.exists(path) and os.path.exists(_edit_path(path)):
        return _edit_path(path)
    return path


def _load_pair(tile_path, mask_path):
    # The modification times are part of the cache key, so an edited file is read again
    mtimes = tuple(os.path.getmtime(p) if os.path.exists(p) else 0 for p in (tile_path, mask_path))
    return _load_pair_cached(tile_path, mask_path, mtimes)


@lru_cache(maxsize=32)
def _load_pair_cached(tile_path, mask_path, mtimes):
    image = cv2.imread(tile_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(tile_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(mask_path)
    if mask.ndim == 3:
        mask = mask[..., 0]
    return image, mask


def _to_jpeg(rgb, quality=90):
    return cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def dataset_viewer(start_dataset=None, display_size=450):
    state = {"df": None, "classes": None, "bg": None}
    prefetcher = ThreadPoolExecutor(max_workers=2)

    # ---------------- widgets ----------------
    dataset_dd = widgets.Dropdown(options=list(DATASETS), value=start_dataset or list(DATASETS)[0],
                                  description="Dataset", layout=widgets.Layout(width="380px"))
    prev_btn = widgets.Button(description="◀ Prev", layout=widgets.Layout(width="80px"))
    next_btn = widgets.Button(description="Next ▶", layout=widgets.Layout(width="80px"))
    index_sl = widgets.IntSlider(min=0, max=0, description="Index", continuous_update=False,
                                 layout=widgets.Layout(width="420px"))
    command = widgets.Text(placeholder="Enter = next | p = prev | e = edit | number | name",
                           description="Command", layout=widgets.Layout(width="380px"))
    alpha_sl = widgets.FloatSlider(value=0.45, min=0, max=1, step=0.05, description="Alpha",
                                   continuous_update=False, layout=widgets.Layout(width="250px"))
    hide_bg = widgets.Checkbox(value=True, description="No overlay on background", indent=False)
    size_dd = widgets.Dropdown(options=[300, 450, 600, 800, 1000], value=display_size,
                               description="Size", layout=widgets.Layout(width="150px"))
    info = widgets.HTML()
    legend = widgets.HTML()
    panels = {name: widgets.Image(format="jpeg") for name in ["Image", "Mask", "Overlay"]}

    # ---------------- logic ----------------
    def csv_paths(idx):
        row = state["df"].iloc[idx]
        return row.iloc[1], row.iloc[0]  # (tile, mask): column 0 = mask, column 1 = tile

    def paths(idx):
        # Where the files are now (they may have the Edit_ prefix)
        return tuple(_resolve(p) for p in csv_paths(idx))

    def toggle_edit():
        """Rename tile + mask to 'Edit_<name>', or back to the original (CSV) name."""
        tile_csv, mask_csv = csv_paths(index_sl.value)
        to_edit = os.path.exists(tile_csv)  # tile has its original name -> mark it
        renames = []
        for path in (tile_csv, mask_csv):
            src, dst = (path, _edit_path(path)) if to_edit else (_edit_path(path), path)
            if os.path.exists(dst) and not os.path.exists(src):
                continue  # this file is already in the wanted state
            if not os.path.exists(src) or os.path.exists(dst):
                info.value += f"<br><b style='color:red'>Not renamed: cannot move {src} -> {dst}</b>"
                return
            renames.append((src, dst))

        done = []
        try:
            for src, dst in renames:
                os.rename(src, dst)
                done.append((src, dst))
        except Exception as e:
            for src, dst in reversed(done):  # undo, so tile and mask stay together
                os.rename(dst, src)
            info.value += f"<br><b style='color:red'>Rename failed, nothing changed: {e}</b>"
            return
        render()

    def prefetch(idx):
        n = len(state["df"])
        for j in (idx + 1, idx + 2):
            if j < n:
                prefetcher.submit(_load_pair, *paths(j))

    def render(*_):
        df = state["df"]
        if df is None or len(df) == 0:
            info.value = "<b>Empty dataset</b>"
            return
        idx = index_sl.value
        tile_path, mask_path = paths(idx)
        try:
            image, mask = _load_pair(tile_path, mask_path)
        except Exception as e:
            info.value = f"<b style='color:red'>Error loading {idx}: {e}</b>"
            return

        classes, bg = state["classes"], state["bg"]
        lut = np.full((256, 3), (255, 0, 255), dtype=np.uint8)  # unknown values -> magenta
        for value, (_, color) in classes.items():
            lut[value] = color

        # Resize for display (nearest for the mask)
        h, w = mask.shape
        size = size_dd.value
        dsize = (size, max(1, int(round(h * size / w))))
        img_s = cv2.resize(image, dsize, interpolation=cv2.INTER_AREA)
        mask_s = cv2.resize(mask, dsize, interpolation=cv2.INTER_NEAREST)
        color_s = lut[mask_s]

        a = alpha_sl.value
        overlay = img_s.astype(np.float32)
        region = ~np.isin(mask_s, bg) if hide_bg.value else np.ones(mask_s.shape, bool)
        overlay[region] = (1 - a) * overlay[region] + a * color_s[region]
        overlay = overlay.astype(np.uint8)

        panels["Image"].value = _to_jpeg(img_s)
        panels["Mask"].value = _to_jpeg(color_s, quality=95)
        panels["Overlay"].value = _to_jpeg(overlay)

        # Info + legend with the % of pixels of each class in this tile
        counts = np.bincount(mask.ravel(), minlength=256)
        total = counts.sum()
        unknown = [v for v in np.nonzero(counts)[0] if v not in classes]
        size_warn = "" if image.shape[:2] == mask.shape else \
            f" <b style='color:red'>tile {image.shape[:2]} != mask {mask.shape}</b>"
        marked = os.path.basename(tile_path).startswith(EDIT_PREFIX)
        info.value = (
            f"<b>Index {idx}</b> <span style='color:gray'>(0-{len(df) - 1})</span>"
            + (" &nbsp; <b style='color:darkorange'>[MARKED FOR EDIT]</b>" if marked else "")
            + f" &nbsp; {os.path.basename(tile_path)}"
            f" &nbsp; <span style='color:gray'>{w}x{h}</span>{size_warn}"
            + (f"<br><b style='color:magenta'>Unknown mask values: {unknown}</b>" if unknown else "")
        )
        rows = []
        for value, (name, color) in classes.items():
            pct = 100 * counts[value] / total
            style = "" if counts[value] else "opacity:0.35"
            rows.append(
                f"<span style='{style};margin-right:14px;white-space:nowrap'>"
                f"<span style='display:inline-block;width:12px;height:12px;background:rgb{color};"
                f"border:1px solid #555;vertical-align:middle'></span> {value}: {name} "
                f"<b>{pct:.2f}%</b></span>"
            )
        legend.value = " ".join(rows)

        prefetch(idx)

    def go_to(idx):
        idx = int(np.clip(idx, 0, len(state["df"]) - 1))
        if idx == index_sl.value:
            render()
        else:
            index_sl.value = idx  # triggers render

    def load_dataset(*_):
        csv, classes, bg = DATASETS[dataset_dd.value]
        state["df"] = pd.read_csv(os.path.join(DATASETS_ROOT, csv)).reset_index(drop=True)
        state["classes"], state["bg"] = classes, bg
        index_sl.max = max(0, len(state["df"]) - 1)
        go_to(0)

    def on_command(box):
        text = box.value.strip()
        box.value = ""
        n = len(state["df"])
        if text == "":
            go_to((index_sl.value + 1) % n)
        elif text in ("p", "-"):
            go_to((index_sl.value - 1) % n)
        elif text == "e":
            toggle_edit()
        elif text.isdigit():
            go_to(int(text))
        else:
            # Search the current file names (so "Edit_" finds the marked pairs)
            order = list(range(index_sl.value + 1, n)) + list(range(0, index_sl.value + 1))
            match = next((i for i in order if text in os.path.basename(paths(i)[0])), None)
            if match is None:
                info.value += f"<br><b style='color:red'>No file contains '{text}'</b>"
            else:
                go_to(match)

    prev_btn.on_click(lambda _: go_to((index_sl.value - 1) % len(state["df"])))
    next_btn.on_click(lambda _: go_to((index_sl.value + 1) % len(state["df"])))
    index_sl.observe(render, names="value")
    for wdg in (alpha_sl, hide_bg, size_dd):
        wdg.observe(render, names="value")
    dataset_dd.observe(load_dataset, names="value")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # on_submit is deprecated in ipywidgets 8 but still works
        command.on_submit(on_command)

    # ---------------- layout ----------------
    def panel(name):
        return widgets.VBox([widgets.HTML(f"<b>{name}</b>"), panels[name]])

    ui = widgets.VBox([
        widgets.HBox([dataset_dd, size_dd, alpha_sl, hide_bg]),
        widgets.HBox([prev_btn, next_btn, index_sl, command]),
        info,
        legend,
        widgets.HBox([panel("Image"), panel("Mask"), panel("Overlay")]),
    ])
    load_dataset()
    display(ui)
    return ui


viewer = dataset_viewer()
