import pandas as pd
import numpy as np
import logging
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    数据预处理类，负责处理缺失值、编码类别特征和划分数据集
    """
    
    def __init__(self):
        self.label_encoders = {}
        self.age_impute_strategy = 'median'
        self.embarked_impute_strategy = 'mode'
        # 票价分箱的边界（在训练集上计算）
        self.fare_q_bins = None
        self.fare_fill_value = None
    
    def handle_missing_values(self, df, is_train=True):
        """
        处理缺失值（年龄和登船港口）
        
        参数:
            df: 输入DataFrame
            is_train: 是否为训练集（用于确定是否存储策略参数）
        
        返回:
            处理后的DataFrame
        """
        df_copy = df.copy()
        
        # 处理年龄缺失值
        if 'Age' in df_copy.columns:
            if is_train:
                # 训练集时计算统计值
                if self.age_impute_strategy == 'median':
                    self.age_fill_value = df_copy['Age'].median()
                elif self.age_impute_strategy == 'mean':
                    self.age_fill_value = df_copy['Age'].mean()
                else:
                    raise ValueError(f"不支持的年龄填充策略: {self.age_impute_strategy}")
                
                logger.info(f"使用 {self.age_impute_strategy} 填充年龄缺失值，值为: {self.age_fill_value:.2f}")
            
            # 填充年龄缺失值
            df_copy['Age'] = df_copy['Age'].fillna(self.age_fill_value)
            logger.info(f"已填充 {df['Age'].isnull().sum()} 个年龄缺失值")
        
        # 处理登船港口缺失值
        if 'Embarked' in df_copy.columns:
            if is_train:
                # 训练集时计算众数
                if self.embarked_impute_strategy == 'mode':
                    self.embarked_fill_value = df_copy['Embarked'].mode()[0]
                else:
                    raise ValueError(f"不支持的登船港口填充策略: {self.embarked_impute_strategy}")
                
                logger.info(f"使用众数填充登船港口缺失值，值为: {self.embarked_fill_value}")
            
            # 填充登船港口缺失值
            df_copy['Embarked'] = df_copy['Embarked'].fillna(self.embarked_fill_value)
            logger.info(f"已填充 {df['Embarked'].isnull().sum()} 个登船港口缺失值")
        
        # 处理票价缺失值
        if 'Fare' in df_copy.columns:
            if is_train:
                # 训练集时计算中位数
                self.fare_fill_value = df_copy['Fare'].median()
                logger.info(f"使用中位数填充票价缺失值，值为: {self.fare_fill_value:.2f}")
            
            # 填充票价缺失值
            fare_null_count = df_copy['Fare'].isnull().sum()
            df_copy['Fare'] = df_copy['Fare'].fillna(self.fare_fill_value)
            if fare_null_count > 0:
                logger.info(f"已填充 {fare_null_count} 个票价缺失值")
        
        return df_copy
    
    def encode_categorical_features(self, df, encoding_type='label', is_train=True):
        """
        编码类别特征（性别、港口）
        
        参数:
            df: 输入DataFrame
            encoding_type: 编码类型 ('label' 或 'onehot')
            is_train: 是否为训练集
        
        返回:
            处理后的DataFrame
        """
        df_copy = df.copy()
        
        # 需要编码的特征
        categorical_features = ['Sex', 'Embarked']
        
        for feature in categorical_features:
            if feature not in df_copy.columns:
                continue
            
            if encoding_type == 'label':
                # 标签编码
                if is_train:
                    le = LabelEncoder()
                    df_copy[feature] = le.fit_transform(df_copy[feature])
                    self.label_encoders[feature] = le
                    logger.info(f"对 {feature} 进行标签编码，类别: {list(le.classes_)}")
                else:
                    le = self.label_encoders[feature]
                    df_copy[feature] = le.transform(df_copy[feature])
            
            elif encoding_type == 'onehot':
                # 独热编码
                if is_train:
                    # 使用pandas的get_dummies
                    dummies = pd.get_dummies(df_copy[feature], prefix=feature, drop_first=True)
                    self.label_encoders[feature] = dummies.columns.tolist()
                    
                    # 合并回原数据
                    df_copy = pd.concat([df_copy, dummies], axis=1)
                    df_copy = df_copy.drop(columns=[feature])
                    
                    logger.info(f"对 {feature} 进行独热编码，生成列: {dummies.columns.tolist()}")
                else:
                    # 测试集使用训练集的编码方式
                    dummies = pd.get_dummies(df_copy[feature], prefix=feature)
                    
                    # 确保列与训练集一致
                    for col in self.label_encoders[feature]:
                        if col not in dummies.columns:
                            dummies[col] = 0
                    
                    # 只保留训练集中存在的列
                    dummies = dummies[self.label_encoders[feature]]
                    
                    # 合并回原数据
                    df_copy = pd.concat([df_copy, dummies], axis=1)
                    df_copy = df_copy.drop(columns=[feature])
            
            else:
                raise ValueError(f"不支持的编码类型: {encoding_type}")
        
        return df_copy
    
    def feature_engineering(self, df, is_train=True):
        """
        特征工程：创建新特征
        
        参数:
            df: 输入DataFrame
            is_train: 是否为训练集（用于确定是否存储票价分箱边界）
        
        返回:
            处理后的DataFrame
        """
        df_copy = df.copy()
        
        # 1. 家庭规模
        if 'SibSp' in df_copy.columns and 'Parch' in df_copy.columns:
            df_copy['FamilySize'] = df_copy['SibSp'] + df_copy['Parch'] + 1
            logger.info("创建新特征: FamilySize (家庭规模)")
        
        # 2. 是否独自旅行
        if 'FamilySize' in df_copy.columns:
            df_copy['IsAlone'] = (df_copy['FamilySize'] == 1).astype(int)
            logger.info("创建新特征: IsAlone (是否独自旅行)")
        
        # 3. 年龄分段（使用固定边界，不需要从训练集学习）
        if 'Age' in df_copy.columns:
            df_copy['AgeGroup'] = pd.cut(df_copy['Age'], 
                                         bins=[0, 18, 35, 50, 100], 
                                         labels=[0, 1, 2, 3])
            logger.info("创建新特征: AgeGroup (年龄分段)")
        
        # 4. 票价分段（使用训练集的分位数边界）
        if 'Fare' in df_copy.columns:
            if is_train:
                # 在训练集上计算4分位数边界
                # 使用 qcut 计算边界
                _, self.fare_q_bins = pd.qcut(
                    df_copy['Fare'], 4, labels=[0, 1, 2, 3], retbins=True, duplicates='drop'
                )
                # 确保边界包含最小值和最大值
                self.fare_q_bins[0] = -np.inf
                self.fare_q_bins[-1] = np.inf
                
                logger.info(f"在训练集上计算票价分箱边界: {self.fare_q_bins}")
                
                # 使用这些边界进行分箱
                df_copy['FareGroup'] = pd.cut(
                    df_copy['Fare'], bins=self.fare_q_bins, labels=[0, 1, 2, 3], include_lowest=True
                )
            else:
                # 测试集使用训练集的边界
                if self.fare_q_bins is None:
                    raise ValueError("票价分箱边界尚未计算，请先在训练集上运行")
                
                logger.info(f"使用训练集的票价分箱边界: {self.fare_q_bins}")
                
                # 使用训练集的边界进行分箱
                df_copy['FareGroup'] = pd.cut(
                    df_copy['Fare'], bins=self.fare_q_bins, labels=[0, 1, 2, 3], include_lowest=True
                )
            
            logger.info("创建新特征: FareGroup (票价分段)")
        
        # 5. 从姓名中提取称号（如果有Name列）
        if 'Name' in df_copy.columns:
            # 提取称号如 Mr, Mrs, Miss 等
            df_copy['Title'] = df_copy['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
            
            # 合并稀有称号
            title_mapping = {
                'Mr': 0, 'Miss': 1, 'Mrs': 2, 'Master': 3,
                'Dr': 3, 'Rev': 3, 'Col': 3, 'Major': 3,
                'Mlle': 1, 'Ms': 1, 'Mme': 2, 'Lady': 3,
                'Countess': 3, 'Capt': 3, 'Sir': 3, 'Don': 3,
                'Jonkheer': 3, 'Dona': 3
            }
            df_copy['Title'] = df_copy['Title'].map(title_mapping).fillna(3)
            logger.info("创建新特征: Title (从姓名提取的称号)")
        
        return df_copy
    
    def prepare_features(self, df, target_col='Survived', drop_cols=None, 
                         encoding_type='label', is_train=True):
        """
        综合预处理流程：处理缺失值、特征工程、编码
        
        参数:
            df: 输入DataFrame
            target_col: 目标列名
            drop_cols: 需要删除的列名列表
            encoding_type: 编码类型
            is_train: 是否为训练集
        
        返回:
            X: 特征矩阵
            y: 目标向量（如果存在目标列）
        """
        df_copy = df.copy()
        
        # 处理缺失值
        df_copy = self.handle_missing_values(df_copy, is_train)
        
        # 特征工程
        df_copy = self.feature_engineering(df_copy, is_train)
        
        # 确定需要删除的列
        if drop_cols is None:
            drop_cols = []
        
        # 默认删除的列（如果存在）
        default_drop = ['PassengerId', 'Name', 'Ticket', 'Cabin', 
                        'Class', 'Who', 'AdultMale', 'Deck', 
                        'EmbarkTown', 'Alive', 'Alone']
        for col in default_drop:
            if col in df_copy.columns and col not in drop_cols:
                drop_cols.append(col)
        
        # 删除不需要的列
        logger.info(f"删除以下列: {drop_cols}")
        existing_drop_cols = [col for col in drop_cols if col in df_copy.columns]
        df_copy = df_copy.drop(columns=existing_drop_cols)
        
        # 分离目标变量和特征
        y = None
        if target_col in df_copy.columns:
            y = df_copy[target_col].values
            X_df = df_copy.drop(columns=[target_col])
        else:
            X_df = df_copy
        
        # 编码类别特征
        X_df = self.encode_categorical_features(X_df, encoding_type, is_train)
        
        # 确保所有列都是数值类型
        X_df = X_df.apply(pd.to_numeric, errors='coerce')
        
        # 检查是否还有缺失值
        if X_df.isnull().any().any():
            logger.warning(f"特征矩阵中仍存在缺失值，将使用0填充")
            X_df = X_df.fillna(0)
        
        X = X_df.values
        
        logger.info(f"特征矩阵形状: {X.shape}")
        if y is not None:
            logger.info(f"目标向量形状: {y.shape}")
        
        # 保存特征名称
        self.feature_names = X_df.columns.tolist()
        logger.info(f"特征名称: {self.feature_names}")
        
        return X, y
    
    def split_data(self, X, y, test_size=0.2, random_state=42, stratify=True):
        """
        划分训练集和测试集
        
        参数:
            X: 特征矩阵
            y: 目标向量
            test_size: 测试集比例
            random_state: 随机种子
            stratify: 是否分层抽样
        
        返回:
            X_train, X_test, y_train, y_test
        """
        stratify_param = y if stratify else None
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify_param
        )
        
        logger.info(f"训练集形状: X={X_train.shape}, y={y_train.shape}")
        logger.info(f"测试集形状: X={X_test.shape}, y={y_test.shape}")
        
        # 检查类别分布
        if y is not None:
            logger.info(f"训练集类别分布: {pd.Series(y_train).value_counts(normalize=True).to_dict()}")
            logger.info(f"测试集类别分布: {pd.Series(y_test).value_counts(normalize=True).to_dict()}")
        
        return X_train, X_test, y_train, y_test
    
    def get_feature_names(self):
        """
        获取特征名称列表
        """
        return getattr(self, 'feature_names', None)


if __name__ == "__main__":
    # 测试数据预处理
    from data_loader import load_titanic_data, explore_data
    
    # 加载数据
    train_df, test_df = load_titanic_data()
    
    # 创建预处理对象
    preprocessor = DataPreprocessor()
    
    # 准备训练数据
    X_train, y_train = preprocessor.prepare_features(
        train_df, target_col='Survived', encoding_type='label', is_train=True
    )
    
    # 准备测试数据
    X_test, y_test = preprocessor.prepare_features(
        test_df, target_col='Survived', encoding_type='label', is_train=False
    )
    
    # 获取特征名称
    feature_names = preprocessor.get_feature_names()
    print(f"\n特征名称: {feature_names}")
