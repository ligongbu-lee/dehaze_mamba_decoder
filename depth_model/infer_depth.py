# 文件用途：RA-Depth深度图推理模块，供训练时动态生成深度图使用
# 修改日期：2024-06-22
# 用于集成到数据集，实现训练时自动生成深度图
# -----------------------------
import os
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import sys

# 保证可以import networks
sys.path.append(os.path.dirname(__file__))
import networks

class RA_Depth_Infer:
    def __init__(self, model_dir=None, device=None):
        if model_dir is None:
            model_dir = os.path.join(os.path.dirname(__file__), 'models', 'RA-Depth')
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        encoder_path = os.path.join(model_dir, "encoder.pth")
        depth_decoder_path = os.path.join(model_dir, "depth.pth")

        # 加载encoder
        self.encoder = networks.hrnet18(False)
        loaded_dict_enc = torch.load(encoder_path, map_location=self.device)
        self.feed_height = loaded_dict_enc['height']
        self.feed_width = loaded_dict_enc['width']
        filtered_dict_enc = {k: v for k, v in loaded_dict_enc.items() if k in self.encoder.state_dict()}
        self.encoder.load_state_dict(filtered_dict_enc)
        self.encoder.to(self.device)
        self.encoder.eval()

        # 加载decoder
        self.depth_decoder = networks.DepthDecoder_MSF(
            num_ch_enc=self.encoder.num_ch_enc, scales=range(1))
        loaded_dict = torch.load(depth_decoder_path, map_location=self.device)
        self.depth_decoder.load_state_dict(loaded_dict)
        self.depth_decoder.to(self.device)
        self.depth_decoder.eval()

        # 预处理
        self.transform = transforms.Compose([
            transforms.Resize((self.feed_height, self.feed_width)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    def infer(self, img):
        """
        img: numpy.ndarray (HWC, BGR, [0,1]) 或 PIL.Image
        返回: numpy.ndarray (H, W), 归一化到[0,1]
        """
        if isinstance(img, np.ndarray):
            # BGR to RGB
            img = img[:, :, [2, 1, 0]]
            img = Image.fromarray((img * 255).astype(np.uint8))
        elif isinstance(img, Image.Image):
            pass
        else:
            raise ValueError("img必须是numpy.ndarray或PIL.Image")
        image = self.transform(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.encoder(image)
            output = self.depth_decoder(features)
        # output是dict，取output[('disp', 0)]
        disp = output[('disp', 0)].squeeze().cpu().numpy()
        # 反归一化到[0,1]
        disp = (disp - disp.min()) / (disp.max() - disp.min() + 1e-8)
        return disp 