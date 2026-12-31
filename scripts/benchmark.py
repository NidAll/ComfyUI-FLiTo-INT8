"""Time FLiTo inside your running ComfyUI, with your own launch flags.

    python scripts/benchmark.py --image cutout.png --url http://127.0.0.1:8188

The image is a PNG with a transparent background that is already in ComfyUI/input. Times come from ComfyUI's own
history, so they cover everything a click on Run costs. Loaded models are unloaded first. Standard library only.
"""

import argparse
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import threading
import time
import urllib.request

WORKFLOW = Path(__file__).resolve().parents[1] / "workflows" / "cutout_to_splat-api.json"


def call(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data, {"Content-Type": "application/json"}), timeout=30) as r:
        return json.load(r)


def run(url, graph):
    prompt = call(url + "/prompt", {"prompt": graph})["prompt_id"]
    while prompt not in (history := call(f"{url}/history/{prompt}")):
        time.sleep(0.05)
    status = history[prompt]["status"]
    events = {name: data for name, data in status["messages"]}
    if status["status_str"] != "success":
        raise SystemExit(f"run failed: {events.get('execution_error', status)}")
    return (events["execution_success"]["timestamp"] - events["execution_start"]["timestamp"]) / 1000


class PeakVRAM(threading.Thread):
    """Highest memory use of the whole card (desktop included), sampled by nvidia-smi."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.stopped = 0, threading.Event()

    def run(self):
        while shutil.which("nvidia-smi") and not self.stopped.wait(0.1):
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            self.peak = max([self.peak, *(int(v) for v in out.split() if v.isdigit())])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", required=True)
    p.add_argument("--url", default="http://127.0.0.1:8188")
    p.add_argument("--model", default="flito_1step_int8_convrot.safetensors")
    p.add_argument("--attention", default="auto", choices=("auto", "int8", "pytorch"))
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--save", action="store_true", help="also time the PLY export")
    p.add_argument("--json", help="write the results here")
    args = p.parse_args()
    graph = json.loads(WORKFLOW.read_text())
    graph["1"]["inputs"]["image"] = args.image
    graph["4"]["inputs"].update(model_name=args.model, attention=args.attention)
    if not args.save:  # stop at the splat: count it, write nothing
        del graph["7"], graph["8"]
        graph["7"] = {"class_type": "GetSplatCount", "inputs": {"splat": ["6", 0]}}
        graph["8"] = {"class_type": "PreviewAny", "inputs": {"source": ["7", 1]}}
    seed = time.time_ns() % 2 ** 32
    free = json.dumps({"unload_models": True, "free_memory": True}).encode()
    urllib.request.urlopen(urllib.request.Request(args.url + "/free", free, {"Content-Type": "application/json"}), timeout=30).close()
    time.sleep(1)
    vram = PeakVRAM()
    vram.start()

    def timed(new_image):
        nonlocal seed
        seed += 1
        graph["6"]["inputs"]["seed"] = seed
        if new_image:  # changes the crop, so the image encoder has to run again
            graph["5"]["inputs"]["keep_optical_axis"] = not graph["5"]["inputs"]["keep_optical_axis"]
        return run(args.url, graph)

    result = {"model": args.model, "attention": args.attention, "first_run_s": timed(False)}
    result["new_seed_s"] = [timed(False) for _ in range(args.runs)]
    result["new_image_s"] = [timed(True) for _ in range(args.runs)]
    vram.stopped.set()
    result["card_peak_mib"] = vram.peak
    print(f"first run (loads the model)   {result['first_run_s']:.2f} s")
    for key, name in (("new_seed_s", "same image, new seed"), ("new_image_s", "new image")):
        print(f"{name:29s} {statistics.median(result[key]):.2f} s median of {args.runs}   best {min(result[key]):.2f} s")
    print(f"peak memory on the card       {vram.peak} MiB" if vram.peak else "nvidia-smi not found: no memory figure")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
