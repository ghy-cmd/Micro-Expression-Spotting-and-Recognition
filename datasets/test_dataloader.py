"""
测试和示例：LOSO数据加载器使用方法
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import LOSOMicroExpressionDataset, get_all_subjects, create_loso_dataloaders


def test_composite_dataset():
    """测试和示例1: Composite数据集组 (CASME2 + SMIC + SAMM)"""
    print("\n" + "="*80)
    print("测试 Composite 数据集组 (CASME2 + SMIC + SAMM)")
    print("="*80)
    
    # 获取所有被试
    all_subjects = get_all_subjects('composite')
    print(f"\n所有被试数量: {len(all_subjects)}")
    print(f"前10个被试: {all_subjects[:10]}")
    
    # 选择一个被试作为测试集
    test_subjects = [all_subjects[0]]
    print(f"\n测试被试: {test_subjects}")
    
    # 创建训练集
    print("\n创建训练集...")
    train_dataset = LOSOMicroExpressionDataset(
        dataset_group='composite',
        test_subjects=test_subjects,
        mode='train'
    )
    
    # 创建测试集
    print("\n创建测试集...")
    test_dataset = LOSOMicroExpressionDataset(
        dataset_group='composite',
        test_subjects=test_subjects,
        mode='test'
    )
    
    # 测试加载一个样本
    if len(train_dataset) > 0:
        print(f"\n从训练集加载第一个样本...")
        features, label = train_dataset[0]
        
        print(f"  人脸特征形状: {features['face_features'].shape}")
        print(f"  光流特征形状: {features['optical_flow'].shape}")
        print(f"  标签: {label}")
        
        # 获取样本信息
        sample_info = train_dataset.get_sample_info(0)
        print(f"  样本信息: {sample_info['id']} - {sample_info['dataset']} - {sample_info['subject']} - {sample_info['emotion']}")
        
        print("\n✓ Composite数据集测试通过!")
    else:
        print("\n✗ 训练集为空!")


def test_casme3_dataset():
    """测试和示例2: CASME3数据集"""
    print("\n" + "="*80)
    print("测试 CASME3 数据集")
    print("="*80)
    
    # 获取所有被试
    all_subjects = get_all_subjects('casme3')
    print(f"\n所有被试数量: {len(all_subjects)}")
    print(f"前10个被试: {all_subjects[:10]}")
    
    # 选择一个被试作为测试集
    test_subjects = [all_subjects[0]]
    print(f"\n测试被试: {test_subjects}")
    
    # 创建训练集
    print("\n创建训练集...")
    train_dataset = LOSOMicroExpressionDataset(
        dataset_group='casme3',
        test_subjects=test_subjects,
        mode='train'
    )
    
    # 创建测试集
    print("\n创建测试集...")
    test_dataset = LOSOMicroExpressionDataset(
        dataset_group='casme3',
        test_subjects=test_subjects,
        mode='test'
    )
    
    # 测试加载一个样本
    if len(train_dataset) > 0:
        print(f"\n从训练集加载第一个样本...")
        features, label = train_dataset[0]
        
        print(f"  人脸特征形状: {features['face_features'].shape}")
        print(f"  光流特征形状: {features['optical_flow'].shape}")
        print(f"  标签: {label}")
        
        # 获取样本信息
        sample_info = train_dataset.get_sample_info(0)
        print(f"  样本信息: {sample_info['id']} - {sample_info['dataset']} - {sample_info['subject']} - {sample_info['emotion']}")
        
        print("\n✓ CASME3数据集测试通过!")
    else:
        print("\n✗ 训练集为空!")


def example_dataloader_usage():
    """示例3: 使用DataLoader批量加载数据"""
    print("\n" + "="*80)
    print("示例: 使用DataLoader批量加载")
    print("="*80)
    
    # 获取所有被试
    all_subjects = get_all_subjects('composite')
    test_subjects = [all_subjects[0]]
    
    # 使用便捷函数创建DataLoader
    train_loader, test_loader = create_loso_dataloaders(
        dataset_group='composite',
        test_subjects=test_subjects,
        batch_size=8,
        num_workers=0  # 示例中使用0，实际训练可以设置为4或更多
    )
    
    print(f"\n训练集batch数量: {len(train_loader)}")
    print(f"测试集batch数量: {len(test_loader)}")
    
    # 查看第一个batch
    print("\n训练集第一个batch:")
    for features, labels in train_loader:
        print(f"  Face features shape: {features['face_features'].shape}")
        print(f"  Optical flow shape: {features['optical_flow'].shape}")
        print(f"  Labels: {labels}")
        print(f"  Batch size: {len(labels)}")
        break
    
    print("\n✓ DataLoader测试通过!")


def example_loso_cross_validation():
    """示例4: LOSO交叉验证"""
    print("\n" + "="*80)
    print("示例: LOSO交叉验证")
    print("="*80)
    
    # 获取所有被试
    all_subjects = get_all_subjects('composite')
    print(f"\n总被试数: {len(all_subjects)}")
    
    # LOSO: 每个被试轮流作为测试集（只展示前3个fold）
    print("\nLOSO交叉验证方案 (展示前3个fold):")
    for i, test_subject in enumerate(all_subjects[:3]):
        print(f"\nFold {i+1}: 测试被试 = {test_subject}")
        
        train_loader, test_loader = create_loso_dataloaders(
            dataset_group='composite',
            test_subjects=[test_subject],
            batch_size=8,
            num_workers=0
        )
        
        print(f"  训练样本数: {len(train_loader.dataset)}")
        print(f"  测试样本数: {len(test_loader.dataset)}")
        
        # 在实际使用中，这里会进行模型训练和测试
        # accuracy = train_and_test(model, train_loader, test_loader)
    
    print("\n✓ LOSO交叉验证示例完成!")


if __name__ == '__main__':
    # 测试Composite数据集
    try:
        test_composite_dataset()
    except Exception as e:
        print(f"\n✗ Composite数据集测试失败:")
        print(f"  错误: {e}")
        import traceback
        traceback.print_exc()
    
    # 测试CASME3数据集
    try:
        test_casme3_dataset()
    except Exception as e:
        print(f"\n✗ CASME3数据集测试失败:")
        print(f"  错误: {e}")
        import traceback
        traceback.print_exc()
    
    # DataLoader使用示例
    try:
        example_dataloader_usage()
    except Exception as e:
        print(f"\n✗ DataLoader示例失败:")
        print(f"  错误: {e}")
        import traceback
        traceback.print_exc()
    
    # LOSO交叉验证示例
    try:
        example_loso_cross_validation()
    except Exception as e:
        print(f"\n✗ LOSO交叉验证示例失败:")
        print(f"  错误: {e}")
        import traceback
        traceback.print_exc()

