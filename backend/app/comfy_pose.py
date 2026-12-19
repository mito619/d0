"""Run an operator-configured ComfyUI API workflow on the local machine."""
import json
import os
import time
from pathlib import Path

import httpx
from fastapi import HTTPException


def edit(reference: bytes, guide: bytes, action: str, seed: int) -> bytes:
    config = os.getenv("DND_COMFY_POSE_WORKFLOW")
    workflow = Path(config) if config else Path(__file__).resolve().parents[1] / "comfy-flux-pose.json"
    try:
        graph = json.loads(workflow.read_text(encoding="utf-8-sig"))
        with httpx.Client(base_url="http://127.0.0.1:8188", timeout=30, trust_env=False) as client:
            def upload(data, name):
                response = client.post("/upload/image", files={"image": (name, data, "image/png")})
                response.raise_for_status()
                result = response.json()
                return "/".join(filter(None, (result.get("subfolder"), result["name"])))

            names = {
                "$DND_REFERENCE": lambda: upload(reference, f"dnd-reference-{os.urandom(8).hex()}.png"),
                "$DND_POSE": lambda: upload(guide, f"dnd-pose-{os.urandom(8).hex()}.png"),
                "$DND_ACTION": lambda: action if config else (
                    "Edit the person from the first image to follow the pose in the second image. "
                    "Keep the same face, clothes and props. "
                    "Render the result as a hand-painted 2D fantasy character illustration. "
                    "Match the brushwork, painted shading, stylized contours and color palette of the first image. "
                    "Use painterly textures and simplified illustrated surfaces instead of photographic skin detail or a glossy 3D render. "
                    "The second image is only a pose guide. Full body, plain gray background. "
                    "One character with exactly two arms and two hands. Replace the old arm positions. "
                    "For a pointing or waving gesture, move one existing hand from its old position. "
                    "If both hands held an instrument, the gesturing hand must release it and only "
                    "the other hand may hold it. Remove the old grip of the gesturing hand. "
                    f"Requested action: {action}. Preserve the hand-painted illustration style."
                ),
                "$DND_SEED": lambda: seed,
            }
            if not isinstance(graph, dict) or not graph or any(
                not isinstance(node, dict) or "class_type" not in node or not isinstance(node.get("inputs"), dict)
                for node in graph.values()
            ):
                raise ValueError("Нужен экспорт Save (API Format).")
            inputs = [node["inputs"] for node in graph.values()]
            if not all(any(token in fields.values() for fields in inputs) for token in ("$DND_REFERENCE", "$DND_POSE")):
                raise ValueError("В workflow нужны входы $DND_REFERENCE и $DND_POSE.")
            resolved = {}
            for fields in inputs:
                for key, value in fields.items():
                    if isinstance(value, str) and value in names:
                        if value not in resolved:
                            resolved[value] = names[value]()
                        fields[key] = resolved[value]
            response = client.post("/prompt", json={"prompt": graph})
            response.raise_for_status()
            job = response.json()["prompt_id"]
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                response = client.get(f"/history/{job}")
                response.raise_for_status()
                result = response.json().get(job)
                if result:
                    for output in result.get("outputs", {}).values():
                        for item in output.get("images", []):
                            if item.get("type") == "output":
                                response = client.get("/view", params={k: item[k] for k in ("filename", "subfolder", "type") if k in item})
                                response.raise_for_status()
                                return response.content
                    raise ValueError("ComfyUI не вернул изображение. Проверьте узел Save Image и журнал ComfyUI.")
                time.sleep(2)
    except (httpx.HTTPError, OSError, ValueError, KeyError) as exc:
        raise HTTPException(502, f"Ошибка режима ComfyUI: {exc}") from exc
    raise HTTPException(504, "ComfyUI не завершил задачу за 10 минут.")
