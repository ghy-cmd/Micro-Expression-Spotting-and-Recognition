# 微表情分析可视化系统

基于 PyTorch + Flask 的微表情分析 Web 可视化平台，提供两大功能：

| 功能 | 说明 |
|------|------|
| **微表情识别**（功能一）| 上传短视频片段，自动预处理后用 PGCAN 模型进行情绪分类 |
| **长视频微表情检测**（功能二）| 上传任意长视频，自动人脸裁剪 + 滑窗推理，定位所有微表情区间 |

> 基于端到端的微表情识别与检测可视化平台 · 支持 CASME2 / SAMM / SMIC / CAS(ME)³ 数据集

---

## 快速启动

### 1. 安装依赖

```bash
# 项目根目录
pip install flask flask-cors
# 已有依赖（若未安装）
pip install torch torchvision opencv-python dlib scipy natsort einops
```

### 2. 确认权重文件

```
weights/
├── dlib/
│   └── shape_predictor_68_face_landmarks.dat   # dlib 68点关键点
└── WFLW_STARLoss_NME_4_02_FR_2_32_AUC_0_605.pkl  # HRNet 特征提取
```

如需下载 dlib 模型：
```bash
wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
bzip2 -d shape_predictor_68_face_landmarks.dat.bz2
mkdir -p weights/dlib
mv shape_predictor_68_face_landmarks.dat weights/dlib/
```

### 3. 默认模型路径

| 功能 | 权重路径 | 配置路径 |
|------|----------|----------|
| 识别（功能一）| `checkpoints/ablations/ablation_face_input_onset/composite/subject_6/best_model.pth` | `results/ablations/tmp_configs/ablation_face_input_onset.yaml` |
| 检测（功能二）| `checkpoints/detection_ablation_sammlv_scales_02_04_08_12_best/subject_006/best_model.pth` | `results/detection_ablations_sammlv/logs/full.yaml` |

### 4. 启动服务

**方式一（推荐）：从项目根目录运行**
```bash
# 项目根目录：micro-expression/
python -m webapp.app
```

**方式二：直接运行**
```bash
cd micro-expression
python webapp/app.py
```

**启动后访问：** `http://localhost:5000`

---

## 系统架构

```
webapp/
├── app.py                      # Flask 应用主入口
├── config.py                   # 配置：模型路径、参数、扫描函数
├── api/
│   ├── recognition.py          # 功能一 API（同步推理）
│   └── detection.py            # 功能二 API（异步任务 + 轮询）
├── core/
│   ├── preprocessor.py         # 统一预处理（解帧/裁剪/顶点/特征/光流）
│   ├── recognizer.py           # PGCAN 推理封装 + 全局缓存
│   └── detector.py             # MultiScaleDetector 推理封装 + 全局缓存
├── static/
│   ├── css/style.css           # 自定义样式
│   └── js/
│       ├── recognition.js      # 功能一前端
│       └── detection.js        # 功能二前端（轮询 + Chart.js）
└── templates/
    ├── base.html               # 基础模板（导航栏）
    ├── index.html              # 首页
    ├── recognition.html        # 识别页
    └── detection.html          # 检测页
```

---

## API 接口

### 功能一：微表情识别

```
POST /api/recognition/infer
  Body (multipart/form-data):
    video:        视频文件
    ckpt_path:    模型权重路径（可选）
    device:       cpu / cuda（可选，默认 cpu）
  Response:
    { task_id, emotion, emotion_cn, confidence, probabilities,
      onset_frame_idx, apex_frame_idx, total_frames, fps,
      onset_img_b64, apex_img_b64, flow_img_b64,
      processing_time, error }

GET /api/recognition/checkpoints
  Response: { checkpoints: [{ ckpt_path, display_name }] }
```

### 功能二：长视频检测

```
POST /api/detection/submit
  Body (multipart/form-data):
    video:       视频文件
    ckpt_path:   检测模型权重路径（可选）
    device:      cpu / cuda（可选，默认 cpu）
  Response: { task_id, status }

GET /api/detection/status/<task_id>
  Response: { task_id, status, progress, message, error }

GET /api/detection/result/<task_id>
  Response: { task_id, status, result: {
    det_score, cls_probs, intervals, total_frames, fps_used,
    processing_time, video_name
  }}

GET /api/detection/checkpoints
  Response: { checkpoints: [{ ckpt_path, display_name }] }
```

---

## 预处理流水线说明

两个功能均使用相同的预处理流水线，与 CASME2 / SAMM / SMIC / CAS(ME)³ 数据集预处理保持一致：

1. **人脸裁剪**（`FaceCropper`）：dlib 68 点关键点，输出 256×256
   - 短片段：第一帧检测，全帧复用变换矩阵
   - 长视频：每 0.5s 重新检测（适应头部运动）

2. **顶点帧检测**（`ApexDetector`）：光应变 + UPC 方法
   - 仅功能一使用（短片段自动找 onset/apex 帧）

3. **HRNet 特征提取**（`FeatureExtractorWrapper`）：
   - 输出 (2, 256, 64, 64)（onset + apex 帧）

4. **光流提取**（`OpticalFlowExtractor`）：TV-L1 算法
   - 3 通道：[u, v, strain]，(3, 256, 256)

---

## 模型切换（即插即用）

- 界面上的"模型配置"下拉菜单会自动扫描所有可用 checkpoint
- 识别模型扫描路径：`checkpoints/ablations/*/composite/*/best_model.pth`
- 检测模型扫描路径：`checkpoints/detection_*/subject_*/best_model.pth`
- 模型实例全局缓存，同一权重文件只初始化一次
