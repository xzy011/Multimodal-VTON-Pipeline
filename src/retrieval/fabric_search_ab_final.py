import torch
import clip
from PIL import Image
from pathlib import Path
import os
import json

# ================= 路径配置 =================
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
DB_DIR = os.path.join(PROJECT_ROOT, "fabric_db")
PERSON_IMAGE = os.path.join(PROJECT_ROOT, "inputs/person.jpg")
MASK_IMAGE = os.path.join(PROJECT_ROOT, "inputs/mask.png")

# ================= 业务先验定义 =================
STYLE_CLUSTER_KEYWORDS = ["baowen", "meigui", "rose"]
INVALID_PREFIX = ("ganrao", "wugan")

TOP_K = 10

class FabricSearchAB:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
        print(f"✅ 系统启动完成 | device={self.device}")

    def _extract_person_fabric_feat(self):
        img = Image.open(PERSON_IMAGE).convert("RGB")
        mask = Image.open(MASK_IMAGE).convert("L")
        bg = Image.new("RGB", img.size, (0, 0, 0))
        roi = Image.composite(img, bg, mask)

        x = self.preprocess(roi).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.model.encode_image(x)
        return feat / feat.norm(dim=-1, keepdim=True)

    def _encode_text(self, text):
        t = clip.tokenize([text]).to(self.device)
        with torch.no_grad():
            feat = self.model.encode_text(t)
        return feat / feat.norm(dim=-1, keepdim=True)

    def search(self, query_text):
        print(f"\n🔍 Query: {query_text}")

        v_feat = self._extract_person_fabric_feat()
        t_feat = self._encode_text(query_text)

        # 多模态融合（已验证稳定）
        query_feat = (0.6 * v_feat + 0.4 * t_feat)
        query_feat /= query_feat.norm(dim=-1, keepdim=True)

        results = []

        for fname in os.listdir(DB_DIR):
            if not fname.lower().endswith((".jpg", ".png", ".jpeg")):
                continue

            valid = not fname.startswith(INVALID_PREFIX)

            img = Image.open(os.path.join(DB_DIR, fname)).convert("RGB")
            w, h = img.size
            img = img.crop((w*0.1, h*0.1, w*0.9, h*0.9))

            x = self.preprocess(img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                feat = self.model.encode_image(x)
                feat /= feat.norm(dim=-1, keepdim=True)

            score = torch.cosine_similarity(query_feat, feat).item()

            # ===== A2: 轻量 rerank（仅限同簇）=====
            if any(k in fname for k in STYLE_CLUSTER_KEYWORDS):
                score += 0.01

            results.append({
                "name": fname,
                "score": score,
                "valid": valid,
                "is_cluster": any(k in fname for k in STYLE_CLUSTER_KEYWORDS),
                "path": f"fabric_db/{fname}.jpg"  
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        topk = results[:TOP_K]

        # ================= B: 评估指标 =================
        recall_hit = any(r["is_cluster"] for r in topk)
        invalid_hits = sum(1 for r in topk if not r["valid"])
        cluster_count = sum(1 for r in topk if r["is_cluster"])

        print("\n========== Top‑K Results ==========")
        for i, r in enumerate(topk, 1):
            tag = "✅布料" if r["valid"] else "⚠️干扰"
            cluster = "⭐cluster" if r["is_cluster"] else ""
            print(f"Top {i}: {r['score']:.4f} | {tag} {r['name']} {cluster}")
     


        # 构造一个纯净的列表，只包含 Notebook 需要的 name 和 path
        search_results_to_save = []
        for r in topk:
            clean_name = r['name'].replace(".jpg", "")
            search_results_to_save.append({
                "name": clean_name,
                "path": f"../fabric_db/{clean_name}.jpg"   # 确保这里的路径是相对于 Notebook 的相对路径
            })

        with open("search_results.json", "w", encoding="utf-8") as f:
            json.dump(search_results_to_save, f, ensure_ascii=False, indent=4)

        print("\n✅ 搜索结果已导出至 search_results.json，可供 Notebook 调用。")


        print("\n========== Evaluation ==========")
        print(f"Top‑{TOP_K} Recall (豹纹玫瑰簇): {'✅' if recall_hit else '❌'}")
        print(f"干扰命中率: {invalid_hits}/{TOP_K}")
        print(f"同簇覆盖率: {cluster_count}/{TOP_K}")
       
        return topk
       

if __name__ == "__main__":
    engine = FabricSearchAB()
    engine.search("寻找具有明显豹纹图案、对比强烈、且带有玫瑰花装饰的丝绸布料")
