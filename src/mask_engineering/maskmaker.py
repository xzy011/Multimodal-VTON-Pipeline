import torch
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
import os

def generate_mask(image_path, output_path):
    # 1. 加载预训练的 DeepLabV3 模型
    model = models.segmentation.deeplabv3_resnet50(weights='DeepLabV3_ResNet50_Weights.DEFAULT').eval()
    
    # 2. 图像预处理
    input_image = Image.open(image_path).convert("RGB")
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    input_tensor = preprocess(input_image).unsqueeze(0)

    # 3. 推理
    with torch.no_grad():
        output = model(input_tensor)['out'][0]
    output_predictions = output.argmax(0).byte().cpu().numpy()

    # 4. 提取特定类别 (在 COCO 数据集中，15通常是人/衣服相关的分割)
    # 我们这里简单处理：将“人”的轮廓提取出来，再通过颜色或位置细化
    mask = (output_predictions == 15).astype(np.uint8) * 255
    
    # 5. 优化 Mask：因为旗袍长，我们保留人体躯干部分，去除头部（简单高度裁剪）
    h, w = mask.shape
    mask[0:int(h*0.2), :] = 0 # 抹除顶部20%区域（通常是头）
    
    # 6. 保存
    cv2.imwrite(output_path, mask)
    print(f"✅ Mask 已生成并保存至: {output_path}")

if __name__ == "__main__":
    img_p = "inputs/person.jpg"
    out_p = "inputs/mask.png"
    if not os.path.exists("inputs"): os.makedirs("inputs")
    generate_mask(img_p, out_p)
