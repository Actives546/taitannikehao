import pandas as pd
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_titanic_data(data_path=None, download=True):
    """
    加载泰坦尼克号数据集
    
    参数:
        data_path: 数据文件路径（可选）
        download: 是否从Kaggle下载（如果本地不存在）
    
    返回:
        train_df: 训练集DataFrame
        test_df: 测试集DataFrame
    """
    if data_path is None:
        data_path = os.getcwd()
    
    train_path = os.path.join(data_path, 'train.csv')
    test_path = os.path.join(data_path, 'test.csv')
    
    # 检查本地文件是否存在
    if os.path.exists(train_path) and os.path.exists(test_path):
        logger.info("从本地加载数据集...")
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
    elif download:
        # 尝试从Kaggle下载
        try:
            logger.info("从Kaggle下载数据集...")
            # 这里简化处理，实际项目中需要配置Kaggle API
            # 提供一个示例URL或者使用seaborn内置的泰坦尼克数据集
            import seaborn as sns
            
            # seaborn只包含训练数据，我们将其分为训练和测试
            full_df = sns.load_dataset('titanic')
            
            # 将seaborn的数据转换为与Kaggle一致的格式
            full_df = _convert_seaborn_to_kaggle_format(full_df)
            
            # 划分为训练和测试集（80-20划分）
            from sklearn.model_selection import train_test_split
            train_df, test_df = train_test_split(full_df, test_size=0.2, random_state=42)
            
            # 保存到本地
            train_df.to_csv(train_path, index=False)
            test_df.to_csv(test_path, index=False)
            
            logger.info(f"数据集已保存到: {data_path}")
        except Exception as e:
            logger.error(f"下载数据集失败: {e}")
            logger.info("请手动下载Kaggle泰坦尼克数据集到当前目录")
            raise
    else:
        raise FileNotFoundError("未找到数据集文件，且下载选项为False")
    
    logger.info(f"训练集形状: {train_df.shape}")
    logger.info(f"测试集形状: {test_df.shape}")
    
    return train_df, test_df


def _convert_seaborn_to_kaggle_format(df):
    """
    将seaborn的泰坦尼克数据集转换为Kaggle格式
    """
    # 复制数据
    df_copy = df.copy()
    
    # 重命名列以匹配Kaggle格式
    df_copy = df_copy.rename(columns={
        'survived': 'Survived',
        'pclass': 'Pclass',
        'sex': 'Sex',
        'age': 'Age',
        'sibsp': 'SibSp',
        'parch': 'Parch',
        'fare': 'Fare',
        'embarked': 'Embarked',
        'class': 'Class',
        'who': 'Who',
        'adult_male': 'AdultMale',
        'deck': 'Deck',
        'embark_town': 'EmbarkTown',
        'alive': 'Alive',
        'alone': 'Alone'
    })
    
    # 添加PassengerId列
    df_copy['PassengerId'] = range(1, len(df_copy) + 1)
    
    # 添加Name列（使用占位符）
    df_copy['Name'] = [f'Passenger_{i}' for i in range(1, len(df_copy) + 1)]
    
    # 添加Ticket列
    df_copy['Ticket'] = [f'Ticket_{i}' for i in range(1, len(df_copy) + 1)]
    
    # 添加Cabin列
    df_copy['Cabin'] = df_copy['Deck'].fillna('')
    
    return df_copy


def explore_data(df, name="数据集"):
    """
    探索数据集的基本信息
    
    参数:
        df: 要探索的DataFrame
        name: 数据集名称
    """
    logger.info(f"\n{'='*50}")
    logger.info(f"{name} 探索")
    logger.info(f"{'='*50}")
    
    # 基本信息
    logger.info(f"\n形状: {df.shape}")
    
    # 列信息
    logger.info(f"\n列名: {df.columns.tolist()}")
    
    # 数据类型
    logger.info(f"\n数据类型:\n{df.dtypes}")
    
    # 前5行
    logger.info(f"\n前5行:\n{df.head()}")
    
    # 统计信息
    logger.info(f"\n数值列统计:\n{df.describe()}")
    
    # 缺失值统计
    missing = df.isnull().sum()
    missing_percent = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        '缺失数量': missing,
        '缺失百分比': missing_percent
    })
    missing_df = missing_df[missing_df['缺失数量'] > 0].sort_values(
        by='缺失数量', ascending=False
    )
    logger.info(f"\n缺失值统计:\n{missing_df}")
    
    # 目标变量分布（如果存在）
    if 'Survived' in df.columns:
        logger.info(f"\n生存情况分布:\n{df['Survived'].value_counts(normalize=True)}")


if __name__ == "__main__":
    # 测试数据加载
    train_df, test_df = load_titanic_data()
    explore_data(train_df, "训练集")
    explore_data(test_df, "测试集")
