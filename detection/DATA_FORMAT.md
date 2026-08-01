"""
数据维度说明文档

## SAMM-LV数据集特征维度

### 1. 人脸特征 (face_features)

**维度**: `(B, 5, 256, 64, 64)`

**时间点说明**:
- `[:, 0]`: reference_frame (参考帧，t=0)
- `[:, 1]`: reference_frame - 5 (-0.025s)
- `[:, 2]`: reference_frame - 20 (-0.1s)
- `[:, 3]`: reference_frame - 40 (-0.2s)
- `[:, 4]`: reference_frame - 80 (-0.4s)

**使用方式**:
```python
# 获取参考帧
reference = face_features[:, 0, :, :, :]  # (B, 256, 64, 64)

# 获取过去的帧
past_frames = face_features[:, 1:, :, :, :]  # (B, 4, 256, 64, 64)

# 计算运动差值
face_diffs = reference[:, None, :, :, :] - past_frames  # (B, 4, 256, 64, 64)
# 这样得到4个不同时间尺度的运动信息
```

### 2. 光流特征 (optical_flows)

**维度**: `(B, 4, 3, H, W)`

**时间尺度说明**:
- `[:, 0]`: flow from (ref-5) to ref (0.025s尺度)
- `[:, 1]`: flow from (ref-20) to ref (0.1s尺度)
- `[:, 2]`: flow from (ref-40) to ref (0.2s尺度)
- `[:, 3]`: flow from (ref-80) to ref (0.4s尺度)

**3通道内容**:
- `[:, :, 0]`: flow_u (x方向光流)
- `[:, :, 1]`: flow_v (y方向光流)
- `[:, :, 2]`: magnitude (光流幅值)

### 3. 模型输入适配

#### 方案A: 单尺度训练（当前实现）

使用ProgressiveGuidedCrossAttentionNet（需要2帧输入）:

```python
# 选择最短时间尺度(0.025s)
face_input = torch.cat([
    face_features[:, 1:2, :, :, :],  # -0.025s的帧
    face_features[:, 0:1, :, :, :]   # 参考帧
], dim=1)  # (B, 2, 256, 64, 64)

optical_flow_input = optical_flows[:, 0, :, :, :]  # (B, 3, H, W)
```

#### 方案B: 多尺度训练（未来实现）

使用MultiScaleTemporalDetector:

```python
# 准备4个尺度的face输入
multiscale_face = []
for i in range(4):
    face_pair = torch.cat([
        face_features[:, i+1:i+2, :, :, :],  # 过去的帧
        face_features[:, 0:1, :, :, :]       # 参考帧
    ], dim=1)  # (B, 2, 256, 64, 64)
    multiscale_face.append(face_pair)

multiscale_face = torch.stack(multiscale_face, dim=1)  # (B, 4, 2, 256, 64, 64)

# 光流已经是多尺度格式
multiscale_optical_flows = optical_flows  # (B, 4, 3, H, W)

# 输入到MultiScaleTemporalDetector
logits = model(multiscale_face, multiscale_optical_flows)
```

### 4. 参考帧位置的重要性

⚠️ **注意**: 参考帧在 `face_features[:, 0]`

这意味着：
1. 计算差值时要用 `reference - past`
2. 组合成模型输入时要保证时间顺序正确
3. 不要假设参考帧在最后（它在最前面）

### 5. 数据加载顺序

在 `detection/loaders/sammlv_dataset.py` 中：

```python
# 加载顺序
frame_indices = [reference_frame] + [reference_frame - offset for offset in self.time_offsets_frames]

# self.time_offsets_frames = [5, 20, 40, 80]（基于200fps）
# 所以 frame_indices = [ref, ref-5, ref-20, ref-40, ref-80]
```

堆叠后：
```python
features = torch.stack(features, dim=0)  # (5, 256, 64, 64)
# 返回后成为 (B, 5, 256, 64, 64)
```
