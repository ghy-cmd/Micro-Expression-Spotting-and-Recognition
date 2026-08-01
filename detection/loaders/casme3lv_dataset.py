"""
CASME3 Long Video 检测数据集
基于预处理的 CSV 标注和特征，与 SAMMLVDataset 结构完全对称。

路径差异：
  - 人脸特征：{processed_root}/casme3lv_features/face_features/{video_key}/{frame_idx}_feature.pt
  - 光流特征：{processed_root}/casme3lv_features/optical_flow/{sample_id}/flow_{prev}_to_{ref}.pt
  - video_key 格式："{subject}_{video_id}"，例如 "spNO.1_a"
  - 帧号为纯整数（CASME3 color 目录的文件名，无补零）
"""

import torch
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Optional

from .base_dataset import BaseDetectionDataset


class CASME3LVDataset(BaseDetectionDataset):
    """CASME3 Long Video 微表情检测数据集。"""

    def __init__(
        self,
        processed_root: str = 'data/processed',
        test_subjects: List[str] = None,
        mode: str = 'train',
        fps: int = 30,
        scales_sec: List[float] = None,
        precomputed_scales: List[float] = None,
        verbose: bool = True,
    ):
        """
        Args:
            processed_root:      预处理数据根目录
            test_subjects:       测试被试 ID 列表（LOSO）
            mode:                'train' 或 'test'
            fps:                 CASME3-LV 帧率（color 视频通常 30fps）
            scales_sec:          本次训练的尺度子集（秒），来自 config.model.scales
            precomputed_scales:  预处理超集（秒），来自 config.model.precomputed_scales
            verbose:             是否打印统计
        """
        self.processed_root = Path(processed_root)
        self.fps = fps

        self.time_offsets_sec    = list(scales_sec) if scales_sec else [0.025, 0.1, 0.2, 0.4]
        self.time_offsets_frames = [int(t * fps) for t in self.time_offsets_sec]
        self.num_scales          = len(self.time_offsets_sec)

        # scales ⊆ precomputed_scales 校验
        if precomputed_scales is not None:
            def _close(a, b): return abs(a - b) < 1e-6
            missing = [s for s in self.time_offsets_sec
                       if not any(_close(s, p) for p in precomputed_scales)]
            if missing:
                raise ValueError(
                    f"scales_sec 中有尺度未被预处理：{missing}\n"
                    f"  训练 scales : {self.time_offsets_sec}\n"
                    f"  预处理超集  : {precomputed_scales}\n"
                    f"请重新运行: python scripts/preprocess_dataset.py --dataset casme3lv --stage extract_features "
                    f"--scales {' '.join(str(s) for s in sorted(set(precomputed_scales) | set(self.time_offsets_sec)))}"
                )

        if verbose:
            precomputed_str = f" (超集: {precomputed_scales})" if precomputed_scales else ""
            print(f"  Scales: {self.time_offsets_sec} s → {self.time_offsets_frames} frames{precomputed_str}")

        annotation_file = str(self.processed_root / 'casme3lv_annotations.csv')
        super().__init__(
            annotation_file=annotation_file,
            test_subjects=test_subjects or [],
            mode=mode,
            verbose=verbose,
        )

        # 预先缓存目录扫描 + 漏帧 fallback 解析结果，__getitem__ 只做纯字典查找 + torch.load
        # _face_path_cache: video_name -> {frame_idx -> resolved Path}
        # _flow_path_cache: sample_id  -> {(prev_frame, ref_frame) -> resolved Path}
        if verbose:
            print("  预缓存特征路径（含漏帧 fallback）...")
        self._face_path_cache: Dict[str, Dict[int, Path]] = {}
        self._flow_path_cache: Dict[str, Dict[Tuple[int, int], Path]] = {}
        self._build_file_caches()

    # ------------------------------------------------------------------
    # 文件缓存（主进程初始化，worker fork 后直接复用，避免重复 glob / min 查找）
    # ------------------------------------------------------------------

    def _build_file_caches(self):
        """
        扫描所有样本相关目录，预解析每个样本所需的全部文件路径（含漏帧 fallback），
        结果存入 _face_path_cache / _flow_path_cache。
        __getitem__ 只需做 O(1) 字典查找，完全无 I/O 和计算开销。
        """
        face_root = self.processed_root / 'casme3lv_features' / 'face_features'
        flow_root = self.processed_root / 'casme3lv_features' / 'optical_flow'

        # ── Step 1：扫描目录，建立原始文件列表 ──────────────────────────────
        # video_name -> sorted list of available frame indices
        raw_face: Dict[str, List[int]] = {}
        # sample_id  -> {(prev, ref) -> Path}
        raw_flow: Dict[str, Dict[Tuple[int, int], Path]] = {}

        video_names = set(s['video_name'] for s in self.samples)
        sample_ids  = set(str(s['id'])    for s in self.samples)

        for vname in video_names:
            feat_dir = face_root / vname
            frames: List[int] = []
            if feat_dir.exists():
                for f in feat_dir.glob('*_feature.pt'):
                    try:
                        frames.append(int(f.stem.split('_')[0]))
                    except ValueError:
                        pass
            raw_face[vname] = sorted(frames)

        for sid in sample_ids:
            flow_dir = flow_root / sid
            flows: Dict[Tuple[int, int], Path] = {}
            if flow_dir.exists():
                for f in flow_dir.glob('flow_*_to_*.pt'):
                    parts = f.stem.split('_')
                    if len(parts) >= 4:
                        try:
                            flows[(int(parts[1]), int(parts[3]))] = f
                        except ValueError:
                            pass
            raw_flow[sid] = flows

        # ── Step 2：按样本逐一解析所需路径，处理漏帧 ────────────────────────
        for s in self.samples:
            vname  = s['video_name']
            sid    = str(s['id'])
            ref    = int(s['reference_frame'])
            feat_dir = face_root / vname
            flow_dir = flow_root / sid

            available_frames = raw_face.get(vname, [])
            available_flows  = raw_flow.get(sid, {})

            # -- 人脸特征路径解析 --
            face_paths: Dict[int, Path] = {}
            for frame_idx in [ref] + [ref - off for off in self.time_offsets_frames]:
                exact = feat_dir / f"{frame_idx}_feature.pt"
                if exact.exists():
                    face_paths[frame_idx] = exact
                elif available_frames:
                    closest = min(available_frames, key=lambda x: abs(x - frame_idx))
                    face_paths[frame_idx] = feat_dir / f"{closest}_feature.pt"
                # 若 available_frames 为空则不写入，__getitem__ 中触发 FileNotFoundError

            if vname not in self._face_path_cache:
                self._face_path_cache[vname] = {}
            self._face_path_cache[vname].update(face_paths)

            # -- 光流路径解析 --
            flow_paths: Dict[Tuple[int, int], Path] = {}
            for off in self.time_offsets_frames:
                prev = ref - off
                key  = (prev, ref)
                exact = flow_dir / f"flow_{prev}_to_{ref}.pt"
                if exact.exists():
                    flow_paths[key] = exact
                elif available_flows:
                    closest_key = min(
                        available_flows.keys(),
                        key=lambda x: abs(x[0] - prev) + abs(x[1] - ref),
                    )
                    flow_paths[key] = available_flows[closest_key]
                # 若 available_flows 为空则不写入，__getitem__ 中触发 FileNotFoundError

            if sid not in self._flow_path_cache:
                self._flow_path_cache[sid] = {}
            self._flow_path_cache[sid].update(flow_paths)

    # ------------------------------------------------------------------
    # BaseDetectionDataset 必须实现的接口
    # ------------------------------------------------------------------

    def _load_annotations(self) -> pd.DataFrame:
        if not self.annotation_file.exists():
            raise FileNotFoundError(f"标注文件不存在: {self.annotation_file}")
        df = pd.read_csv(self.annotation_file, dtype={'subject': str})
        required = ['id', 'subject', 'video_name', 'reference_frame',
                    'reference_name', 'micro_probability', 'emotion',
                    'label_3class', 'is_neutral']
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"标注文件缺少列: {missing}")
        
        # 过滤掉光流目录缺失或为空的样本，避免训练时崩溃
        flow_root = self.processed_root / 'casme3lv_features' / 'optical_flow'
        valid = df['id'].apply(
            lambda sid: (flow_root / str(sid)).is_dir()
                        and any((flow_root / str(sid)).glob('flow_*.pt'))
        )
        n_skip = (~valid).sum()
        if n_skip > 0:
            print(f"⚠️  跳过 {n_skip} 个光流缺失的样本")
        return df[valid].reset_index(drop=True)

    def _print_statistics(self):
        super()._print_statistics()
        from collections import Counter
        micro   = [s for s in self.samples if not s['is_neutral']]
        neutral = [s for s in self.samples if     s['is_neutral']]
        print(f"{'='*60}")
        print(f"样本类型: 微表情={len(micro)}, 中性={len(neutral)}")
        if micro:
            lname = {0: 'Positive', 1: 'Negative', 2: 'Surprise'}
            for lbl, cnt in sorted(Counter(s['label_3class'] for s in micro).items()):
                print(f"  {lname.get(lbl, lbl)}: {cnt}")
        print(f"{'='*60}\n")

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Dict]:
        sample = self.samples[idx]

        face_features = self._load_face_features(
            video_name=sample['video_name'],
            reference_frame=int(sample['reference_frame']),
        )
        optical_flows = self._load_optical_flow(
            sample_id=sample['id'],
            reference_frame=int(sample['reference_frame']),
        )

        features = {
            'face_features': face_features,   # (num_scales+1, C, H, W)
            'optical_flows': optical_flows,    # (num_scales, 3, H, W)
        }
        target = {
            'label':             int(sample['label_3class']),
            'micro_probability': float(sample['micro_probability']),
            'is_neutral':        bool(sample['is_neutral']),
            'sample_id':         sample['id'],
        }
        return features, target

    # ------------------------------------------------------------------
    # 特征加载（__getitem__ 中调用，只做字典查找 + torch.load，无 I/O 遍历）
    # ------------------------------------------------------------------

    def _load_face_features(self, video_name: str, reference_frame: int) -> torch.Tensor:
        """加载多尺度人脸特征 → (num_scales+1, C, H, W)"""
        path_map = self._face_path_cache.get(video_name, {})
        frame_indices = [reference_frame] + [reference_frame - off for off in self.time_offsets_frames]
        features = []
        for frame_idx in frame_indices:
            feat_path = path_map.get(frame_idx)
            if feat_path is None:
                raise FileNotFoundError(
                    f"人脸特征路径未缓存: video={video_name}, frame={frame_idx}\n"
                    f"请检查: {self.processed_root}/casme3lv_features/face_features/{video_name}/"
                )
            data = torch.load(feat_path, map_location='cpu', weights_only=False)
            feat = data.get('feature', data) if isinstance(data, dict) else data
            features.append(feat)
        return torch.stack(features, dim=0)

    def _load_optical_flow(self, sample_id: str, reference_frame: int) -> torch.Tensor:
        """加载多尺度光流特征 → (num_scales, 3, H, W)"""
        path_map = self._flow_path_cache.get(str(sample_id), {})
        flows = []
        for off in self.time_offsets_frames:
            prev = reference_frame - off
            flow_path = path_map.get((prev, reference_frame))
            if flow_path is None:
                raise FileNotFoundError(
                    f"光流路径未缓存: sample_id={sample_id}, prev={prev}, ref={reference_frame}\n"
                    f"请检查: {self.processed_root}/casme3lv_features/optical_flow/{sample_id}/"
                )
            data = torch.load(flow_path, map_location='cpu', weights_only=False)
            flow = data.get('flow', data) if isinstance(data, dict) else data
            flows.append(flow)
        return torch.stack(flows, dim=0)


# ------------------------------------------------------------------
# 便捷工厂函数
# ------------------------------------------------------------------

def create_casme3lv_dataloaders(
    test_subjects: List[str],
    processed_root: str = 'data/processed',
    batch_size: int = 8,
    num_workers: int = 4,
    scales_sec: Optional[List[float]] = None,
    precomputed_scales: Optional[List[float]] = None,
    verbose: bool = True,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """创建 CASME3-LV 的训练和测试 DataLoader（LOSO）。"""
    common = dict(
        processed_root=processed_root,
        test_subjects=test_subjects,
        scales_sec=scales_sec,
        precomputed_scales=precomputed_scales,
        verbose=verbose,
    )
    train_ds = CASME3LVDataset(mode='train', **common)
    test_ds  = CASME3LVDataset(mode='test', verbose=False,
                                **{k: v for k, v in common.items() if k != 'verbose'})

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, test_loader
