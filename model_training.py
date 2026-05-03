import numpy as np
import logging
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
import joblib
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DecisionTreeTrainer:
    """
    决策树模型训练类，负责训练模型并防止过拟合
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.model = None
        self.best_params_ = None
        self.cv_results_ = None
    
    def create_base_model(self, criterion='gini', max_depth=None, min_samples_split=2,
                          min_samples_leaf=1, min_weight_fraction_leaf=0.0,
                          max_features=None, max_leaf_nodes=None,
                          min_impurity_decrease=0.0, class_weight=None):
        """
        创建基础决策树模型
        
        参数:
            criterion: 分裂标准 ('gini' 或 'entropy')
            max_depth: 树的最大深度（防止过拟合的关键参数）
            min_samples_split: 内部节点分裂所需的最小样本数
            min_samples_leaf: 叶节点所需的最小样本数
            min_weight_fraction_leaf: 叶节点所需的最小权重分数
            max_features: 寻找最佳分裂时考虑的特征数
            max_leaf_nodes: 最大叶节点数
            min_impurity_decrease: 分裂所需的最小不纯度减少
            class_weight: 类别权重
        
        返回:
            DecisionTreeClassifier实例
        """
        self.model = DecisionTreeClassifier(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_features=max_features,
            max_leaf_nodes=max_leaf_nodes,
            min_impurity_decrease=min_impurity_decrease,
            class_weight=class_weight,
            random_state=self.random_state
        )
        
        logger.info(f"创建基础决策树模型，参数: {self.model.get_params()}")
        return self.model
    
    def train(self, X_train, y_train, **kwargs):
        """
        训练模型
        
        参数:
            X_train: 训练特征
            y_train: 训练标签
            **kwargs: 传递给create_base_model的参数
        
        返回:
            训练好的模型
        """
        if self.model is None:
            self.create_base_model(**kwargs)
        
        logger.info(f"开始训练决策树模型...")
        logger.info(f"训练数据形状: X={X_train.shape}, y={y_train.shape}")
        
        self.model.fit(X_train, y_train)
        
        logger.info(f"模型训练完成")
        logger.info(f"树深度: {self.model.get_depth()}")
        logger.info(f"叶节点数: {self.model.get_n_leaves()}")
        
        return self.model
    
    def train_with_overfitting_prevention(self, X_train, y_train, X_val=None, y_val=None,
                                            use_grid_search=True, cv=5, cv_splitter=None):
        """
        训练模型并防止过拟合（通过网格搜索或随机搜索优化超参数）
        
        防止过拟合的关键参数调整:
        1. max_depth: 限制树的深度
        2. min_samples_split: 增加内部节点分裂所需的最小样本数
        3. min_samples_leaf: 增加叶节点所需的最小样本数
        4. max_leaf_nodes: 限制最大叶节点数
        5. min_impurity_decrease: 增加分裂所需的最小不纯度减少
        
        参数:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征（可选）
            y_val: 验证标签（可选）
            use_grid_search: 是否使用网格搜索（否则使用随机搜索）
            cv: 交叉验证折数（当cv_splitter为None时使用）
            cv_splitter: 预定义的交叉验证分割器（如StratifiedKFold对象），
                         用于与其他交叉验证共享同一套数据划分
        
        返回:
            训练好的模型
        """
        logger.info("开始训练模型并防止过拟合...")
        
        # 定义参数网格
        param_grid = {
            'criterion': ['gini', 'entropy'],
            'max_depth': [3, 4, 5, 6, 7, 8, 10, None],
            'min_samples_split': [2, 5, 10, 15, 20],
            'min_samples_leaf': [1, 2, 3, 5, 10],
            'max_leaf_nodes': [None, 10, 20, 30, 50],
            'min_impurity_decrease': [0.0, 0.001, 0.005, 0.01, 0.05],
            'class_weight': [None, 'balanced']
        }
        
        # 确定使用的交叉验证方式
        # 如果提供了 cv_splitter，则使用它（用于与其他交叉验证共享同一套数据划分）
        if cv_splitter is not None:
            actual_cv = cv_splitter
            logger.info("使用预定义的交叉验证分割器（与其他交叉验证共享数据划分）")
        else:
            actual_cv = cv
            logger.info(f"使用默认的 {cv} 折交叉验证")
        
        # 基础模型
        base_model = DecisionTreeClassifier(random_state=self.random_state)
        
        if use_grid_search:
            logger.info("使用网格搜索优化超参数...")
            search = GridSearchCV(
                estimator=base_model,
                param_grid=param_grid,
                cv=actual_cv,
                scoring='accuracy',
                n_jobs=-1,
                verbose=1
            )
        else:
            logger.info("使用随机搜索优化超参数...")
            search = RandomizedSearchCV(
                estimator=base_model,
                param_distributions=param_grid,
                n_iter=100,
                cv=actual_cv,
                scoring='accuracy',
                n_jobs=-1,
                verbose=1,
                random_state=self.random_state
            )
        
        # 执行搜索
        search.fit(X_train, y_train)
        
        # 保存结果
        self.model = search.best_estimator_
        self.best_params_ = search.best_params_
        self.cv_results_ = search.cv_results_
        
        logger.info(f"\n最佳参数: {self.best_params_}")
        logger.info(f"最佳交叉验证准确率: {search.best_score_:.4f}")
        logger.info(f"树深度: {self.model.get_depth()}")
        logger.info(f"叶节点数: {self.model.get_n_leaves()}")
        
        # 如果提供了验证集，评估模型
        if X_val is not None and y_val is not None:
            train_score = self.model.score(X_train, y_train)
            val_score = self.model.score(X_val, y_val)
            
            logger.info(f"\n训练集准确率: {train_score:.4f}")
            logger.info(f"验证集准确率: {val_score:.4f}")
            
            # 检查过拟合
            if train_score - val_score > 0.1:
                logger.warning(f"模型可能存在过拟合！训练-验证准确率差: {train_score - val_score:.4f}")
            else:
                logger.info(f"模型过拟合风险较低，训练-验证准确率差: {train_score - val_score:.4f}")
        
        return self.model
    
    def train_with_early_stopping(self, X_train, y_train, X_val, y_val,
                                    max_depth_range=range(1, 15),
                                    patience=3):
        """
        使用早停策略训练模型（通过验证集性能选择最佳树深度）
        
        参数:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征
            y_val: 验证标签
            max_depth_range: 最大深度范围
            patience: 耐心值（连续多少个epoch没有改善则停止）
        
        返回:
            训练好的模型
        """
        logger.info("使用早停策略训练模型...")
        
        best_score = -1
        best_depth = 1
        best_model = None
        no_improvement_count = 0
        
        train_scores = []
        val_scores = []
        
        for depth in max_depth_range:
            # 训练当前深度的模型
            model = DecisionTreeClassifier(max_depth=depth, random_state=self.random_state)
            model.fit(X_train, y_train)
            
            # 计算分数
            train_score = model.score(X_train, y_train)
            val_score = model.score(X_val, y_val)
            
            train_scores.append(train_score)
            val_scores.append(val_score)
            
            logger.info(f"深度={depth}: 训练准确率={train_score:.4f}, 验证准确率={val_score:.4f}")
            
            # 检查是否是最佳模型
            if val_score > best_score:
                best_score = val_score
                best_depth = depth
                best_model = model
                no_improvement_count = 0
            else:
                no_improvement_count += 1
            
            # 早停检查
            if no_improvement_count >= patience:
                logger.info(f"早停触发！连续{patience}个深度没有改善")
                break
        
        self.model = best_model
        logger.info(f"\n最佳模型: 深度={best_depth}, 验证准确率={best_score:.4f}")
        
        # 保存分数以便后续分析
        self.train_scores = train_scores
        self.val_scores = val_scores
        self.depths_tried = list(max_depth_range)[:len(train_scores)]
        
        return self.model
    
    def get_feature_importance(self, feature_names=None):
        """
        获取特征重要性
        
        参数:
            feature_names: 特征名称列表（可选）
        
        返回:
            特征重要性DataFrame或字典
        """
        if self.model is None:
            raise ValueError("模型尚未训练")
        
        importance = self.model.feature_importances_
        
        if feature_names is not None:
            # 创建DataFrame
            import pandas as pd
            importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importance
            }).sort_values(by='Importance', ascending=False)
            
            logger.info(f"\n特征重要性:\n{importance_df}")
            return importance_df
        else:
            logger.info(f"\n特征重要性: {importance}")
            return importance
    
    def save_model(self, filepath='decision_tree_model.pkl'):
        """
        保存模型到文件
        
        参数:
            filepath: 保存路径
        """
        if self.model is None:
            raise ValueError("模型尚未训练")
        
        # 确保目录存在
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        
        # 保存模型
        joblib.dump({
            'model': self.model,
            'best_params_': self.best_params_,
            'cv_results_': self.cv_results_,
            'random_state': self.random_state
        }, filepath)
        
        logger.info(f"模型已保存到: {filepath}")
    
    def load_model(self, filepath='decision_tree_model.pkl'):
        """
        从文件加载模型
        
        参数:
            filepath: 模型文件路径
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"模型文件不存在: {filepath}")
        
        data = joblib.load(filepath)
        self.model = data.get('model')
        self.best_params_ = data.get('best_params_')
        self.cv_results_ = data.get('cv_results_')
        self.random_state = data.get('random_state', 42)
        
        logger.info(f"模型已从 {filepath} 加载")
        logger.info(f"模型参数: {self.model.get_params()}")
        
        return self.model
    
    def predict(self, X):
        """
        预测
        
        参数:
            X: 特征矩阵
        
        返回:
            预测结果
        """
        if self.model is None:
            raise ValueError("模型尚未训练")
        
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        预测概率
        
        参数:
            X: 特征矩阵
        
        返回:
            概率矩阵
        """
        if self.model is None:
            raise ValueError("模型尚未训练")
        
        return self.model.predict_proba(X)


if __name__ == "__main__":
    # 测试模型训练
    from data_loader import load_titanic_data
    from data_preprocessing import DataPreprocessor
    
    # 加载数据
    train_df, test_df = load_titanic_data()
    
    # 创建预处理对象
    preprocessor = DataPreprocessor()
    
    # 准备训练数据
    X, y = preprocessor.prepare_features(
        train_df, target_col='Survived', encoding_type='label', is_train=True
    )
    
    # 划分训练集和验证集
    X_train, X_val, y_train, y_val = preprocessor.split_data(X, y, test_size=0.2)
    
    # 创建训练器
    trainer = DecisionTreeTrainer()
    
    # 方法1: 基础训练
    print("\n" + "="*60)
    print("方法1: 基础训练（可能过拟合）")
    print("="*60)
    trainer.create_base_model(max_depth=None)  # 不限制深度
    trainer.train(X_train, y_train)
    
    train_acc = trainer.model.score(X_train, y_train)
    val_acc = trainer.model.score(X_val, y_val)
    print(f"训练准确率: {train_acc:.4f}")
    print(f"验证准确率: {val_acc:.4f}")
    print(f"过拟合程度（训练-验证）: {train_acc - val_acc:.4f}")
    
    # 方法2: 带参数调整的训练（防止过拟合）
    print("\n" + "="*60)
    print("方法2: 带参数调整的训练（限制树深度防止过拟合）")
    print("="*60)
    trainer2 = DecisionTreeTrainer()
    trainer2.create_base_model(
        max_depth=4,           # 限制树深度
        min_samples_split=10,  # 增加分裂所需样本数
        min_samples_leaf=3,    # 增加叶节点所需样本数
        max_leaf_nodes=20      # 限制最大叶节点数
    )
    trainer2.train(X_train, y_train)
    
    train_acc2 = trainer2.model.score(X_train, y_train)
    val_acc2 = trainer2.model.score(X_val, y_val)
    print(f"训练准确率: {train_acc2:.4f}")
    print(f"验证准确率: {val_acc2:.4f}")
    print(f"过拟合程度（训练-验证）: {train_acc2 - val_acc2:.4f}")
    
    # 方法3: 网格搜索优化（自动防止过拟合）
    print("\n" + "="*60)
    print("方法3: 网格搜索优化（自动寻找最佳参数防止过拟合）")
    print("="*60)
    trainer3 = DecisionTreeTrainer()
    trainer3.train_with_overfitting_prevention(
        X_train, y_train, X_val, y_val, use_grid_search=True, cv=3
    )
    
    # 获取特征重要性
    feature_names = preprocessor.get_feature_names()
    importance_df = trainer3.get_feature_importance(feature_names)
