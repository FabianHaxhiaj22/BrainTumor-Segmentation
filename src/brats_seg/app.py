"""Gradio demo: segment brain tumor regions on four MRI sequences and browse the slices.

Run locally (after ``python -m brats_seg.space`` has built ``outputs/space``)::

    uv run --no-sync python -m brats_seg.app --weights outputs/space/model/model.pt \\
        --examples outputs/space/examples

On Hugging Face Spaces, ``app.py`` in the Space calls :func:`main` with the defaults
``model/model.pt`` and ``examples/``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import gradio as gr

from brats_seg.inference import InputError, Segmentation, Segmenter
from brats_seg.overlay import (
    OVERLAY_COLORS,
    OVERLAY_NAMES,
    PLANES,
    best_slice,
    plane_size,
    regions_to_overlay,
    render_slice,
    to_display,
)
from brats_seg.sources import CHANNELS

EXAMPLE_FILES = {"FLAIR": "flair", "T1": "t1", "T1c": "t1c", "T2": "t2"}
# Test results of the shipped model (docs/RESULTS.md): run segresnet_baseline_v2, epoch 190,
# 73 test cases of the patient-level split. Update together with the weights.
TEST_DICE = "WT 0.898, TC 0.813, ET 0.758"
REGION_TEXT = {
    "WT": "Whole tumor (edema + core)",
    "TC": "Tumor core (non-enhancing + enhancing)",
    "ET": "Enhancing tumor",
}
DISCLAIMER_HTML = """
<div style="border:2px solid #b45309;background:#fffbeb;color:#451a03;padding:12px 16px;
border-radius:8px;font-size:15px;line-height:1.45">
<strong>&#9888; Not for clinical use. Not medical advice.</strong>
This is a research and portfolio demo. It is not a medical device, has not been clinically
validated or approved, and must not be used to diagnose, treat or make any decision about a
patient. If you have a health concern, talk to a qualified clinician.
</div>
"""
CREDIT_MD = """
**Data and license.** The model was trained on the Medical Segmentation Decathlon
Task01_BrainTumour data (derived from BraTS 2016/2017), licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The trained weights and the
example cases are shared under the same license. Cite: M. Antonelli et al., *Nature
Communications* 13, 4128 (2022); A. L. Simpson et al., arXiv:1902.09063 (2019);
B. H. Menze et al., *IEEE TMI* 34(10), 2015; S. Bakas et al., *Scientific Data* 4, 170117 (2017).
Code: MIT, [GitHub](https://github.com/FabianHaxhiaj22/BrainTumor-Segmentation).
"""


@dataclass
class Example:
    title: str
    files: list[Path]


def find_examples(root: Path | None) -> dict[str, Example]:
    """Example folders with ``flair/t1/t1c/t2.nii.gz`` and an optional ``info.json`` title."""
    found: dict[str, Example] = {}
    if root is None or not Path(root).is_dir():
        return found
    for folder in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        files = [folder / f"{EXAMPLE_FILES[c]}.nii.gz" for c in CHANNELS]
        if not all(f.is_file() for f in files):
            continue
        info_path = folder / "info.json"
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
        found[info.get("title", folder.name)] = Example(info.get("title", folder.name), files)
    return found


def legend_html() -> str:
    swatches = "".join(
        f'<span style="display:inline-block;margin-right:14px"><span style="display:inline-block;'
        f"width:12px;height:12px;background:{c};border-radius:2px;margin-right:5px;"
        f'vertical-align:-1px"></span>{n}</span>'
        for c, n in zip(OVERLAY_COLORS, OVERLAY_NAMES, strict=True)
    )
    return f'<div style="font-size:14px">{swatches}</div>'


def volumes_markdown(result: Segmentation) -> str:
    rows = [f"| **{r}**: {REGION_TEXT[r]} | {v:.1f} |" for r, v in result.volumes_ml().items()]
    return "| Region | Volume (mL) |\n|---|---:|\n" + "\n".join(rows)


def status_markdown(result: Segmentation, title: str, device: str = "CPU") -> str:
    s = result.seconds
    shape = " x ".join(str(n) for n in result.image.shape[1:])
    lines = [
        f"**{title}**: segmented in **{s['total']:.1f} s** on {device} "
        f"(preprocessing {s['preprocess']:.1f} s, model {s['model']:.1f} s). "
        f"Shown: the preprocessed volume, {shape} voxels at 1 mm, cropped to the brain.",
    ]
    lines += [f"\n⚠ {w}" for w in result.warnings]
    return "\n".join(lines)


class DemoApp:
    """Holds the model and caches example results; the Gradio callbacks are its methods."""

    def __init__(self, segmenter: Segmenter, examples: dict[str, Example]) -> None:
        self.segmenter = segmenter
        self.examples = examples
        self._cache: dict[str, tuple[dict, str, str]] = {}
        self.device = segmenter.device.type.upper()

    def _view(self, result: Segmentation) -> dict:
        return {"display": to_display(result.image), "overlay": regions_to_overlay(result.masks)}

    def _outputs(self, view: dict, volumes: str, status: str, plane: str, channel: str, show: bool):
        n = plane_size(view["overlay"].shape, plane)
        index = best_slice(view["overlay"], plane)
        image = self.render(view, plane, index, channel, show)
        slider = gr.Slider(minimum=0, maximum=n - 1, value=index, step=1, interactive=True)
        return view, image, slider, volumes, status

    def segment_uploads(self, flair, t1, t1c, t2, plane: str, channel: str, show: bool):
        try:
            result = self.segmenter([flair, t1, t1c, t2])
        except InputError as exc:
            raise gr.Error(str(exc)) from exc
        view = self._view(result)
        status = status_markdown(result, "Your upload", self.device)
        return self._outputs(view, volumes_markdown(result), status, plane, channel, show)

    def segment_example(self, title: str, plane: str, channel: str, show: bool):
        if title not in self.examples:
            raise gr.Error("Pick an example case first.")
        if title not in self._cache:
            result = self.segmenter(self.examples[title].files)
            status = status_markdown(result, title, self.device)
            self._cache[title] = (self._view(result), volumes_markdown(result), status)
        view, volumes, status = self._cache[title]
        return self._outputs(view, volumes, status, plane, channel, show)

    def render(self, view: dict | None, plane: str, index: float, channel: str, show: bool):
        if not view:
            return None
        display = view["display"][CHANNELS.index(channel)]
        return render_slice(display, view["overlay"] if show else None, plane, int(index))

    def change_plane(self, view: dict | None, plane: str, channel: str, show: bool):
        if not view:
            return None, gr.Slider()
        n = plane_size(view["overlay"].shape, plane)
        index = best_slice(view["overlay"], plane)
        slider = gr.Slider(minimum=0, maximum=n - 1, value=index, step=1)
        return self.render(view, plane, index, channel, show), slider


def build_demo(app: DemoApp) -> gr.Blocks:
    meta = app.segmenter.meta
    # delete_cache: uploaded files are removed from the server every hour (older than 1 h).
    with gr.Blocks(
        title="Brain tumor segmentation demo (not for clinical use)", delete_cache=(3600, 3600)
    ) as demo:
        gr.Markdown("# Brain tumor segmentation on multi-modal MRI")
        gr.HTML(DISCLAIMER_HTML)
        gr.Markdown(
            "A 3D SegResNet predicts three nested tumor regions (whole tumor, tumor core, "
            "enhancing tumor) from four co-registered, skull-stripped MRI sequences, as in "
            f"BraTS. Held-out test Dice: {TEST_DICE} "
            f"(checkpoint from epoch {meta.get('epoch', '?')}). Runs on CPU; one case takes "
            "about 20 to 60 s."
        )
        view = gr.State(None)
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                with gr.Tab("Example case"):
                    titles = list(app.examples)
                    example = gr.Dropdown(
                        choices=titles,
                        value=titles[0] if titles else None,
                        label="Example (held-out test cases, never used in training)",
                    )
                    run_example = gr.Button("Segment example", variant="primary")
                with gr.Tab("Upload your own"):
                    gr.Markdown(
                        "Four NIfTI files (`.nii` / `.nii.gz`), one per sequence, co-registered "
                        "to the same grid and skull-stripped, about 1 mm resolution "
                        "(BraTS-style). Max 60 MB per file. **Do not upload identifiable patient "
                        "data.** Uploads are deleted from the server within about two hours."
                    )
                    files = [
                        gr.File(label=c, file_types=[".nii", ".gz"], type="filepath")
                        for c in CHANNELS
                    ]
                    run_upload = gr.Button("Segment upload", variant="primary")
                status = gr.Markdown()
                volumes = gr.Markdown()
            with gr.Column(scale=2):
                image = gr.Image(label="Slice viewer", type="numpy", interactive=False, height=520)
                gr.HTML(legend_html())
                slider = gr.Slider(0, 1, value=0, step=1, label="Slice", interactive=True)
                with gr.Row():
                    plane = gr.Radio(list(PLANES), value="axial", label="Plane")
                    channel = gr.Radio(list(CHANNELS), value="FLAIR", label="Sequence")
                    show = gr.Checkbox(value=True, label="Show WT / TC / ET overlay")
        gr.Markdown(CREDIT_MD)

        outputs = [view, image, slider, volumes, status]
        run_example.click(app.segment_example, [example, plane, channel, show], outputs)
        run_upload.click(app.segment_uploads, [*files, plane, channel, show], outputs)
        for control in (slider, channel, show):
            control.change(app.render, [view, plane, slider, channel, show], image)
        plane.change(app.change_plane, [view, plane, channel, show], [image, slider])
    return demo


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Launch the Gradio demo.")
    parser.add_argument("--weights", type=Path, default=Path("model/model.pt"))
    parser.add_argument("--examples", type=Path, default=Path("examples"))
    parser.add_argument("--host", default=None, help="e.g. 0.0.0.0 (default: Gradio's)")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args(argv)
    app = DemoApp(Segmenter(args.weights), find_examples(args.examples))
    build_demo(app).queue(default_concurrency_limit=1).launch(
        server_name=args.host, server_port=args.port, max_file_size="60mb"
    )


if __name__ == "__main__":
    main()
