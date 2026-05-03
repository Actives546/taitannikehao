import logging
import argparse
import os

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_full_pipeline(data_path=None, test_size=0.2, 
                      encoding_type='label', use_grid_search=True,
                      cv_folds=5, visualize_tree=True,
                      model_save_path='titanic_decision_tree_model.pkl'):
    """
    运行完整的泰坦尼克号生存预测决策树建模流程
    
    参数:
        data_path: 数据文件路径
        test_size: 测试集比例
        encoding_type: 编码类型 ('label' 或 'onehot')
        use_grid_search: 是否使用网格搜索优化超参数
        cv_folds: 交叉验证折数
        visualize_tree: 是否可视化决策树
        model_save_path: 模型保存路径
    """
    logger.info("="*70)
    logger.info("泰坦尼克号乘客生存预测 - 决策树建模完整流程")
    logger.info("="*70)
    
    # 1. 数据加载
    logger.info("\n【步骤1】加载数据集")
    logger.info("-"*70)
    
    from data_loader import load_titanic_data, explore_data
    
    train_df, test_df = load_titanic_data(data_path)
    
    # 数据探索
    explore_data(train_df, "训练集")
    explore_data(test_df, "测试集")
    
    # 2. 数据预处理
    logger.info("\n【步骤2】数据预处理")
    logger.info("-"*70)
    
    from data_preprocessing import DataPreprocessor
    
    preprocessor = DataPreprocessor()
    
    # 准备特征和目标变量
    logger.info(f"使用 {encoding_type} 编码方式处理类别特征")
    X, y = preprocessor.prepare_features(
        train_df, 
        target_col='Survived', 
        encoding_type=encoding_type,
        is_train=True
    )
    
    # 获取特征名称
    feature_names = preprocessor.get_feature_names()
    logger.info(f"\n最终特征列表: {feature_names}")
    
    # 划分训练集和测试集
    logger.info(f"\n划分数据集，测试集比例: {test_size}")
    X_train, X_test, y_train, y_test = preprocessor.split_data(
        X, y, 
        test_size=test_size,
        stratify=True
    )
    
    # 创建统一的交叉验证分割器（用于网格搜索和交叉验证共享同一套数据划分）
    from sklearn.model_selection import StratifiedKFold
    
    logger.info(f"\n创建统一的分层 {cv_folds} 折交叉验证分割器...")
    logger.info("（网格搜索和交叉验证将使用相同的数据划分，确保结果可比）")
    
    # 使用 StratifiedKFold 保持类别分布，设置固定的 random_state 确保可复现
    cv_splitter = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=42
    )
    
    # 3. 模型训练
    logger.info("\n【步骤3】训练决策树模型")
    logger.info("-"*70)
    
    from model_training import DecisionTreeTrainer
    
    trainer = DecisionTreeTrainer(random_state=42)
    
    if use_grid_search:
        logger.info("使用网格搜索优化超参数以防止过拟合...")
        
        # 关键超参数说明
        logger.info("\n防止过拟合的关键超参数调整策略:")
        logger.info("  - max_depth: 限制树的最大深度（防止过深）")
        logger.info("  - min_samples_split: 增加内部节点分裂所需的最小样本数")
        logger.info("  - min_samples_leaf: 增加叶节点所需的最小样本数")
        logger.info("  - max_leaf_nodes: 限制最大叶节点数")
        logger.info("  - min_impurity_decrease: 增加分裂所需的最小不纯度减少")
        
        # 训练模型（使用统一的交叉验证分割器）
        trainer.train_with_overfitting_prevention(
            X_train, y_train, 
            X_test, y_test,
            use_grid_search=True,
            cv=cv_folds,
            cv_splitter=cv_splitter
        )
        
        logger.info(f"\n最佳模型参数: {trainer.best_params_}")
        
    else:
        logger.info("使用指定参数训练模型...")
        
        # 使用经验参数防止过拟合
        trainer.create_base_model(
            criterion='gini',
            max_depth=4,           # 限制树深度
            min_samples_split=10,  # 增加分裂所需样本数
            min_samples_leaf=3,    # 增加叶节点所需样本数
            max_leaf_nodes=20,     # 限制最大叶节点数
            min_impurity_decrease=0.001,
            class_weight='balanced'
        )
        
        trainer.train(X_train, y_train)
        
        logger.info(f"模型参数: {trainer.model.get_params()}")
        logger.info(f"树深度: {trainer.model.get_depth()}")
        logger.info(f"叶节点数: {trainer.model.get_n_leaves()}")
    
    # 4. 模型评估
    logger.info("\n【步骤4】模型评估")
    logger.info("-"*70)
    
    from model_evaluation import ModelEvaluator
    
    evaluator = ModelEvaluator(trainer.model)
    
    # 比较训练集和测试集性能（过拟合检测）
    evaluator.compare_train_test(X_train, y_train, X_test, y_test)
    
    # 分析特征重要性
    logger.info("\n分析特征重要性...")
    importance_df = evaluator.analyze_feature_importance(
        feature_names, 
        plot=True,  # 绘制图表
        top_n=10
    )
    
    # 绘制学习曲线
    logger.info("\n绘制学习曲线分析偏差和方差...")
    evaluator.plot_learning_curve(X, y, cv=cv_folds)
    
    # 5. 交叉验证（可选增强）
    logger.info("\n【步骤5】交叉验证")
    logger.info("-"*70)
    
    try:
        from cross_validation import CrossValidator
        
        cv = CrossValidator(trainer.model)
        
        # K折交叉验证（使用统一的分割器）
        logger.info(f"执行 {cv_folds} 折交叉验证...")
        logger.info("（使用与网格搜索相同的数据划分，确保结果可比）")
        cv_results = cv.k_fold_cv(
            X_train, y_train, 
            n_splits=cv_folds, 
            shuffle=True,
            cv_splitter=cv_splitter
        )
        
        # 分层K折交叉验证（使用统一的分割器）
        logger.info(f"\n执行分层 {cv_folds} 折交叉验证...")
        logger.info("（使用与网格搜索相同的数据划分，确保结果可比）")
        stratified_results = cv.stratified_k_fold_cv(
            X_train, y_train, 
            n_splits=cv_folds,
            cv_splitter=cv_splitter
        )
        
        # 绘制交叉验证结果
        cv.plot_cv_results()
        
    except Exception as e:
        logger.warning(f"交叉验证模块执行失败: {e}")
        logger.info("跳过交叉验证步骤")
    
    # 6. 决策树可视化
    if visualize_tree:
        logger.info("\n【步骤6】决策树可视化")
        logger.info("-"*70)
        
        try:
            from visualization import TreeVisualizer
            
            visualizer = TreeVisualizer(trainer.model)
            
            # 文本表示
            logger.info("\n决策树文本表示:")
            tree_text = visualizer.export_tree_text(feature_names=feature_names,
                                                      class_names=['未存活', '存活'])
            logger.info(tree_text)
            
            # 图形表示
            logger.info("\n生成决策树图形...")
            visualizer.plot_tree(
                feature_names=feature_names,
                class_names=['未存活', '存活'],
                filled=True,
                rounded=True,
                proportion=True,
                save_path='decision_tree.png'
            )
            
            # 导出为DOT格式
            visualizer.export_graphviz(
                feature_names=feature_names,
                class_names=['未存活', '存活'],
                output_file='decision_tree.dot'
            )
            
        except Exception as e:
            logger.warning(f"决策树可视化失败: {e}")
            logger.info("跳过可视化步骤，建议安装graphviz以获得完整可视化功能")
    
    # 7. 保存模型和报告
    logger.info("\n【步骤7】保存模型和报告")
    logger.info("-"*70)
    
    # 保存模型
    trainer.save_model(model_save_path)
    
    # 生成评估报告
    report_path = 'titanic_model_evaluation_report.txt'
    evaluator.generate_evaluation_report(report_path)
    
    # 8. 最终结果总结
    logger.info("\n" + "="*70)
    logger.info("流程完成总结")
    logger.info("="*70)
    
    # 获取测试集准确率
    test_results = evaluator.evaluation_results.get('测试集', {})
    test_accuracy = test_results.get('accuracy', 'N/A')
    
    logger.info(f"\n最终测试集准确率: {test_accuracy}")
    logger.info(f"\n生成的文件:")
    logger.info(f"  - 模型文件: {model_save_path}")
    logger.info(f"  - 评估报告: {report_path}")
    logger.info(f"  - 特征重要性图: feature_importance.png")
    logger.info(f"  - 学习曲线: learning_curve.png")
    
    if visualize_tree:
        logger.info(f"  - 决策树图: decision_tree.png")
        logger.info(f"  - 决策树DOT文件: decision_tree.dot")
    
    logger.info("\n" + "="*70)
    logger.info("模型解释性说明")
    logger.info("="*70)
    
    logger.info("\n【决策树的可解释性优势】")
    logger.info("1. 直观理解: 决策树以if-then规则的形式展示，易于理解和解释")
    logger.info("2. 特征重要性: 可以清楚地看到哪些特征对预测最重要")
    logger.info("3. 决策路径: 可以追踪单个样本的决策过程")
    logger.info("4. 无需标准化: 对特征尺度不敏感，无需数据标准化")
    
    logger.info("\n【防止过拟合的策略】")
    logger.info("1. 限制树深度 (max_depth): 防止树生长过深")
    logger.info("2. 增加最小样本分裂数 (min_samples_split): 内部节点需要更多样本才能分裂")
    logger.info("3. 增加最小叶节点样本数 (min_samples_leaf): 叶节点需要更多样本")
    logger.info("4. 限制最大叶节点数 (max_leaf_nodes): 控制树的复杂度")
    logger.info("5. 最小不纯度减少 (min_impurity_decrease): 分裂需要显著改善不纯度")
    
    # 显示最重要的几个特征
    if importance_df is not None:
        logger.info("\n【最重要的特征及决策规则示例】")
        top_features = importance_df.head(3)
        for i, (_, row) in enumerate(top_features.iterrows(), 1):
            logger.info(f"  {i}. {row['Feature']} (重要性: {row['Importance_Percent']:.2f}%)")
        
        # 示例决策规则
        if 'Sex' in feature_names:
            logger.info("\n【示例决策规则】")
            logger.info("  IF 性别 = 女性 (Sex=0) THEN 更可能存活")
            logger.info("  ELSE IF 客舱等级 = 1 (Pclass=1) THEN 更可能存活")
            logger.info("  ELSE IF 年龄 < 某个值 THEN 更可能存活")
            logger.info("  ELSE 更可能未存活")
    
    logger.info("\n" + "="*70)
    logger.info("完整流程执行完成！")
    logger.info("="*70)
    
    return {
        'model': trainer.model,
        'preprocessor': preprocessor,
        'evaluator': evaluator,
        'feature_names': feature_names,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test
    }


def predict_survival(model_path, preprocessor, passenger_data):
    """
    使用训练好的模型预测单个乘客的生存情况
    
    参数:
        model_path: 模型文件路径
        preprocessor: 数据预处理器
        passenger_data: 乘客数据字典
    
    返回:
        预测结果和概率
    """
    from model_training import DecisionTreeTrainer
    
    # 加载模型
    trainer = DecisionTreeTrainer()
    trainer.load_model(model_path)
    
    # 准备数据
    import pandas as pd
    df = pd.DataFrame([passenger_data])
    
    # 预处理（假设使用相同的编码方式）
    X, _ = preprocessor.prepare_features(df, target_col=None, is_train=False)
    
    # 预测
    prediction = trainer.predict(X)
    probability = trainer.predict_proba(X)
    
    result = {
        'survived': bool(prediction[0]),
        'survival_probability': probability[0][1],
        'not_survival_probability': probability[0][0]
    }
    
    return result


def parse_arguments():
    """
    解析命令行参数
    """
    parser = argparse.ArgumentParser(
        description='泰坦尼克号乘客生存预测 - 决策树建模工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python main.py                                  # 运行完整流程
  python main.py --test-size 0.3                 # 使用30%数据作为测试集
  python main.py --no-grid-search                 # 不使用网格搜索
  python main.py --cv-folds 3                     # 使用3折交叉验证
  python main.py --no-visualize                   # 不可视化决策树
  python main.py --encoding-type onehot           # 使用独热编码
        """
    )
    
    parser.add_argument(
        '--data-path', '-d',
        type=str,
        default=None,
        help='数据文件路径（默认使用当前目录）'
    )
    
    parser.add_argument(
        '--test-size', '-t',
        type=float,
        default=0.2,
        help='测试集比例（默认: 0.2）'
    )
    
    parser.add_argument(
        '--encoding-type', '-e',
        type=str,
        choices=['label', 'onehot'],
        default='label',
        help='类别特征编码方式（label: 标签编码, onehot: 独热编码，默认: label）'
    )
    
    parser.add_argument(
        '--no-grid-search',
        action='store_true',
        help='不使用网格搜索优化超参数（默认使用）'
    )
    
    parser.add_argument(
        '--cv-folds', '-k',
        type=int,
        default=5,
        help='交叉验证折数（默认: 5）'
    )
    
    parser.add_argument(
        '--no-visualize',
        action='store_true',
        help='不可视化决策树（默认可视化）'
    )
    
    parser.add_argument(
        '--model-save-path', '-m',
        type=str,
        default='titanic_decision_tree_model.pkl',
        help='模型保存路径（默认: titanic_decision_tree_model.pkl）'
    )
    
    return parser.parse_args()


if __name__ == "__main__":
    # 解析命令行参数
    args = parse_arguments()
    
    # 运行完整流程
    results = run_full_pipeline(
        data_path=args.data_path,
        test_size=args.test_size,
        encoding_type=args.encoding_type,
        use_grid_search=not args.no_grid_search,
        cv_folds=args.cv_folds,
        visualize_tree=not args.no_visualize,
        model_save_path=args.model_save_path
    )
