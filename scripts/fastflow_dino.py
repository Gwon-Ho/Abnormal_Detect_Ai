"""FastFlow에 DINOv2 backbone을 붙이는 커스텀 모델.

anomalib FastFlow는 backbone이 4종(cait/deit/resnet18/wide_resnet50_2)으로 고정돼 DINOv2를
지원하지 않는다. 그러나 DINOv2도 timm VisionTransformer이므로, ViT 처리 경로를 DINOv2에 맞게
(prefix 토큰 1개, patch14, embed_dim 384) 고치면 그대로 흐름 학습에 쓸 수 있다.

DinoFastflowModel을 만들어 Fastflow 라이트닝 모듈의 .model 자리에 끼워 넣는다.
"""
import timm
import torch
from torch import nn

from anomalib.models.image.fastflow.anomaly_map import AnomalyMapGenerator
from anomalib.models.image.fastflow.torch_model import FastflowModel, create_fast_flow_block


class DinoFastflowModel(FastflowModel):
    """DINOv2 backbone + FastFlow 정규화 흐름."""

    def __init__(self, input_size, backbone="vit_small_patch14_dinov2.lvd142m",
                 block_index=8, flow_steps=8, conv3x3_only=False, hidden_ratio=1.0, patch=14):
        nn.Module.__init__(self)  # FastflowModel.__init__은 건너뛰고 직접 구성
        self.input_size = tuple(input_size)
        self.block_index = block_index
        self.patch = patch

        self.feature_extractor = timm.create_model(
            backbone, pretrained=True, num_classes=0, img_size=self.input_size[0],
        )
        for p in self.feature_extractor.parameters():
            p.requires_grad = False

        channel = self.feature_extractor.embed_dim   # 384 (vit_small)
        h, w = self.input_size[0] // patch, self.input_size[1] // patch
        self.fast_flow_blocks = nn.ModuleList([
            create_fast_flow_block(input_dimensions=[channel, h, w],
                                   conv3x3_only=conv3x3_only, hidden_ratio=hidden_ratio,
                                   flow_steps=flow_steps)
        ])
        self.anomaly_map_generator = AnomalyMapGenerator(input_size=self.input_size)

    def _get_vit_features(self, input_tensor):
        fe = self.feature_extractor
        feature = fe.patch_embed(input_tensor)                       # (B, N, C)
        cls = fe.cls_token.expand(feature.shape[0], -1, -1)
        feature = torch.cat((cls, feature), dim=1)                   # (B, N+1, C)
        feature = fe.pos_drop(feature + fe.pos_embed)
        for i in range(self.block_index):
            feature = fe.blocks[i](feature)
        feature = fe.norm(feature)
        feature = feature[:, fe.num_prefix_tokens:, :]              # cls 등 prefix 토큰 제거
        b, _, c = feature.shape
        h, w = self.input_size[0] // self.patch, self.input_size[1] // self.patch
        feature = feature.permute(0, 2, 1).reshape(b, c, h, w)
        return [feature]
