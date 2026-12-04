"""Phase 4 VLM backends. generate(images, prompt, pkg, task) -> raw text.

MockBackend : no model. Builds STRUCTURALLY valid answers from the package itself, to smoke-test the pipeline
              (prompts, validation, repair, outputs). Its content is NOT a model result and is never evaluated.
              mode="malformed_once" returns broken JSON on the first call of each task (tests the repair path);
              mode="ungrounded" invents a track ID and a speed claim (tests the validators).
QwenBackend : Qwen3-VL via Hugging Face transformers (needs a GPU: run in the Colab notebook).
"""
from __future__ import annotations

import json
from pathlib import Path


class ReplayBackend:
    """Re-plays the answers a real model gave (phase4/transcripts/rank<N>.json) so the CURRENT validators can be applied
    again without a GPU. Answers are returned per task in recorded order; if the new rules ask for a repair round that
    was never recorded, the last recorded answer of that task is returned (so the result can only get stricter)."""
    name = "replay"

    def __init__(self, clip_dir: Path):
        self.clip_dir = Path(clip_dir)
        v = json.loads((self.clip_dir / "phase4" / "validation.json").read_text(encoding="utf-8"))
        self.name = v["backend"]                       # keep the real backend name (e.g. qwen)
        self.model_repo, self.model_revision = v["model_repo"], v["model_revision"]
        self._rank, self._queue = None, {}

    def generate(self, images, prompt, pkg, task):
        if pkg["candidate_rank"] != self._rank:
            self._rank, self._queue = pkg["candidate_rank"], {}
            t = json.loads((self.clip_dir / "phase4" / "transcripts" / f"rank{self._rank}.json").read_text(encoding="utf-8"))
            for x in t:
                self._queue.setdefault(x["task"], []).append(x["answer"])
        q = self._queue.get(task)
        if q:
            ans = q.pop(0) if len(q) > 1 else q[0]
            return ans
        base = task.split("_", 1)[-1]                  # repairN_timeline -> timeline
        for k in sorted((k for k in self._queue if k.endswith(base)), reverse=True):
            if self._queue[k]:
                return self._queue[k][-1]
        raise KeyError(f"no recorded answer for {task}")


class MockBackend:
    name = "mock"

    def __init__(self, mode: str = "grounded"):
        self.mode, self.calls = mode, {}
        self.model_repo, self.model_revision = "mock", None

    def generate(self, images: list[Path], prompt: str, pkg: dict, task: str) -> str:
        n = self.calls[task] = self.calls.get(task, 0) + 1
        if self.mode == "malformed_once" and n == 1 and not task.startswith("repair"):
            return '{"incident_type": "vehicle_vru", "confidence": '            # truncated JSON
        if task.endswith("classify"):
            return json.dumps({"incident_type": pkg["rule_incident_type"], "confidence": "Weak",
                               "evidence_images": [pkg["images"][0]["index"]],
                               "reason": "Mock answer copied from the CV proposal (not a model judgement)."})
        frames = [im for im in pkg["images"] if im["kind"] == "frame"]
        parts = [p["id"] for p in pkg["participants"]] or pkg["visible_track_ids"][:1]
        events = []
        sig = pkg["signals"][:4] or [{"timestamp_seconds": frames[0]["timestamp_seconds"], "track_ids": parts,
                                      "meaning": "no CV signal"}]
        for i, s in enumerate(sig, 1):
            near = min(frames, key=lambda im: abs(im["timestamp_seconds"] - s["timestamp_seconds"]))
            t = near["timestamp_seconds"]
            events.append({"order": i, "time_range": [t, t], "track_ids": [x for x in s["track_ids"] if x in parts] or parts[:1],
                           "action": f"Mock event restating a CV signal: {s['meaning']}", "evidence_images": [near["index"]],
                           "kind": "observation", "confidence": "Weak", "uncertainty_note": "mock output, not a model result"})
        if self.mode == "ungrounded" and not task.startswith("repair"):
            events[0]["track_ids"] = ["V999"]
            events[0]["action"] = "The car appears to travel at 80 km/h"
        f0 = frames[0]
        boxes = []
        for tid, b in list(f0["track_boxes"].items())[:1]:
            W, H = f0["image_size"]
            s = f0["scale"]
            boxes.append({"track_id": tid, "image": f0["index"],
                          "bbox_2d": [round(b[0] * s / W * 1000), round(b[1] * s / H * 1000),
                                      round(b[2] * s / W * 1000), round(b[3] * s / H * 1000)]})
        return json.dumps({"time_range": pkg["window"], "events": events,
                           "uncertainty_notes": ["Mock backend: structure test only."], "boxes": boxes})


class QwenBackend:
    """Qwen3-VL-*-Instruct with transformers >= 4.57. Greedy decoding (temperature 0). fp16 on T4 (no bf16)."""
    name = "qwen"

    def __init__(self, model_repo: str, revision: str | None = None, dtype: str = "float16", max_new_tokens: int = 1536,
                 load_in_4bit: bool = False):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        # one GPU only ({"": 0} = the first visible GPU; choose it with CUDA_VISIBLE_DEVICES on a shared server)
        kw = {"device_map": {"": 0} if torch.cuda.is_available() else "cpu", "revision": revision}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        else:
            kw["dtype"] = getattr(torch, dtype)          # 'dtype' (transformers >= 4.56; 'torch_dtype' is gone in 5.x)
        self.model = AutoModelForImageTextToText.from_pretrained(model_repo, **kw)
        self.processor = AutoProcessor.from_pretrained(model_repo, revision=revision)
        self.max_new_tokens = max_new_tokens
        src = Path(model_repo) / "SOURCE.json"           # local copy: record the real repo + pinned commit
        if src.exists():
            meta = json.loads(src.read_text())
            self.model_repo, self.model_revision = meta["repo"], meta["revision"]
        else:
            self.model_repo, self.model_revision = model_repo, revision or _resolve_revision(model_repo)

    def generate(self, images: list[Path], prompt: str, pkg: dict, task: str) -> str:
        import torch
        messages = [{"role": "user", "content": build_content(images, prompt)}]
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new, skip_special_tokens=True)[0]


def build_content(images: list[Path], prompt: str) -> list[dict]:
    """Chat content: every image (in order), then the text prompt."""
    return [{"type": "image", "image": str(p)} for p in images] + [{"type": "text", "text": prompt}]


def _resolve_revision(repo: str) -> str | None:
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(repo).sha
    except Exception:
        return None
