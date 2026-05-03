import json
import requests
import uuid
from pathlib import Path

COMFY_SERVER = "http://127.0.0.1:8188"

class VTONPipeline:
    def __init__(self):
        self.client_id = f"vton_{uuid.uuid4().hex[:8]}"

    def load_workflow(self, path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def set_image(self, workflow, node_id, image_path):
        workflow[node_id]["inputs"]["image"] = image_path

    def set_prompt(self, workflow, node_id, text):
        workflow[node_id]["inputs"]["text"] = text

    def submit(self, workflow):
        payload = {
            "prompt": workflow,
            "client_id": self.client_id
        }
        resp = requests.post(f"{COMFY_SERVER}/prompt", json=payload)
        resp.raise_for_status()
        return resp.json()

if __name__ == "__main__":
    pipeline = VTONPipeline()

    workflow = pipeline.load_workflow("workflow_vton_api.json")

    # ⚠️ 以下 node_id 请按你的 JSON 实际填写
    PERSON_NODE = "1"
    MASK_NODE = "2"
    PROMPT_NODE = "5"

    pipeline.set_image(workflow, PERSON_NODE, "inputs/person.jpg")
    pipeline.set_image(workflow, MASK_NODE, "inputs/mask.png")

    pipeline.set_prompt(
        workflow,
        PROMPT_NODE,
        "a woman wearing the exact same traditional Chinese qipao, realistic fabric, high quality"
    )

    result = pipeline.submit(workflow)
    print("✅ VTON task submitted:", result["prompt_id"])
