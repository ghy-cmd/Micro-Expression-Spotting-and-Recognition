"""
SAMM-LV检测数据集测试脚本
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detection.loaders import get_all_subjects, create_sammlv_dataloaders


def test_dataset():
    """测试数据集加载"""
    print("=== 测试SAMM-LV检测数据集 ===\n")
    
    # 1. 获取所有被试
    print("1. 获取所有被试:")
    subjects = get_all_subjects('data/processed/sammlv_annotations.csv')
    print(f"   总被试数: {len(subjects)}")
    print(f"   被试列表: {subjects}\n")
    
    # 2. 测试LOSO数据加载
    if len(subjects) == 0:
        print("错误: 没有找到被试数据")
        return
    
    test_subject = [subjects[0]]
    print(f"2. 测试LOSO数据加载 (测试被试: {test_subject}):")
    
    train_loader, test_loader = create_sammlv_dataloaders(
        test_subjects=test_subject,
        batch_size=4,
        num_workers=0,
        verbose=True
    )
    
    # 3. 测试加载一个batch
    print("\n3. 测试加载训练数据:")
    for batch_idx, (features, targets) in enumerate(train_loader):
        print(f"   Batch {batch_idx+1}:")
        print(f"     face_features shape: {features['face_features'].shape}")
        print(f"     optical_flows shape: {features['optical_flows'].shape}")
        print(f"     labels: {targets['label'].tolist()}")
        print(f"     micro_probabilities: {targets['micro_probability'].tolist()}")
        print(f"     is_neutral: {targets['is_neutral'].tolist()}")
        print(f"     sample_ids: {targets['sample_id'][:2]}...")
        
        if batch_idx >= 2:  # 只测试3个batch
            break
    
    print("\n4. 测试加载测试数据:")
    for batch_idx, (features, targets) in enumerate(test_loader):
        print(f"   Batch {batch_idx+1}:")
        print(f"     face_features shape: {features['face_features'].shape}")
        print(f"     optical_flows shape: {features['optical_flows'].shape}")
        print(f"     labels: {targets['label'].tolist()}")
        
        if batch_idx >= 1:  # 只测试2个batch
            break
    
    print("\n✓ 数据集测试完成!")


if __name__ == '__main__':
    test_dataset()
