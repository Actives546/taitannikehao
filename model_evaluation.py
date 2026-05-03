import numpy as np
import logging
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, precision_recall_curve, auc
)
from sklearn.model_selection import learning_curve
import pandas as pd
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    模型评估类，负责评估模型性能
    """
    
    def __init__(self, model=None):
        self.model = model
        self.evaluation_results = {}
    
    def set_model(self, model):
        """
        设置模型
        """
        self.model = model
    
    def evaluate(self, X, y, dataset_name="数据集"):
        """
        综合评估模型性能
        
        参数:
            X: 特征矩阵
            y: 真实标签
            dataset_name: 数据集名称
        
        返回:
            评估结果字典
        """
        if self.model is None:
            raise ValueError("模型未设置，请先调用set_model()或在初始化时传入模型")
        
        logger.info(f"\n{'='*60}")
        logger.info(f"评估 {dataset_name}")
        logger.info(f"{'='*60}")
        
        # 预测
        y_pred = self.model.predict(X)
        y_proba = self.model.predict_proba(X)[:, 1]  # 正类概率
        
        # 计算各项指标
        results = {}
        
        # 准确率
        accuracy = accuracy_score(y, y_pred)
        results['accuracy'] = accuracy
        logger.info(f"准确率 (Accuracy): {accuracy:.4f}")
        
        # 精确率
        precision = precision_score(y, y_pred)
        results['precision'] = precision
        logger.info(f"精确率 (Precision): {precision:.4f}")
        
        # 召回率
        recall = recall_score(y, y_pred)
        results['recall'] = recall
        logger.info(f"召回率 (Recall): {recall:.4f}")
        
        # F1分数
        f1 = f1_score(y, y_pred)
        results['f1'] = f1
        logger.info(f"F1分数 (F1-Score): {f1:.4f}")
        
        # ROC AUC
        try:
            roc_auc = roc_auc_score(y, y_proba)
            results['roc_auc'] = roc_auc
            logger.info(f"ROC AUC: {roc_auc:.4f}")
        except Exception as e:
            logger.warning(f"无法计算ROC AUC: {e}")
        
        # 混淆矩阵
        cm = confusion_matrix(y, y_pred)
        results['confusion_matrix'] = cm
        logger.info(f"\n混淆矩阵:")
        logger.info(f"                    预测未存活  预测存活")
        logger.info(f"实际未存活 (TN=0)    {cm[0,0]:>6}    {cm[0,1]:>6}")
        logger.info(f"实际存活   (TP=1)    {cm[1,0]:>6}    {cm[1,1]:>6}")
        
        # 详细混淆矩阵指标
        tn, fp, fn, tp = cm.ravel()
        results['tn'] = tn
        results['fp'] = fp
        results['fn'] = fn
        results['tp'] = tp
        
        # 真负率（特异性）
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        results['specificity'] = specificity
        logger.info(f"真负率 (Specificity): {specificity:.4f}")
        
        # 假正率
        fpr = fp / (tn + fp) if (tn + fp) > 0 else 0
        results['fpr'] = fpr
        
        # 假负率
        fnr = fn / (tp + fn) if (tp + fn) > 0 else 0
        results['fnr'] = fnr
        
        # 分类报告
        logger.info(f"\n分类报告:")
        cr = classification_report(y, y_pred, target_names=['未存活', '存活'])
        logger.info(cr)
        results['classification_report'] = cr
        
        # 保存结果
        self.evaluation_results[dataset_name] = results
        
        return results
    
    def compare_train_test(self, X_train, y_train, X_test, y_test):
        """
        比较训练集和测试集性能，检测过拟合
        
        参数:
            X_train: 训练特征
            y_train: 训练标签
            X_test: 测试特征
            y_test: 测试标签
        
        返回:
            比较结果
        """
        logger.info(f"\n{'='*60}")
        logger.info("训练集 vs 测试集 性能比较（过拟合检测）")
        logger.info(f"{'='*60}")
        
        # 评估训练集
        train_results = self.evaluate(X_train, y_train, "训练集")
        
        # 评估测试集
        test_results = self.evaluate(X_test, y_test, "测试集")
        
        # 计算差异
        diff_results = {}
        
        for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
            if metric in train_results and metric in test_results:
                train_val = train_results[metric]
                test_val = test_results[metric]
                diff = train_val - test_val
                diff_results[metric] = {
                    'train': train_val,
                    'test': test_val,
                    'difference': diff
                }
                
                logger.info(f"\n{metric}:")
                logger.info(f"  训练集: {train_val:.4f}")
                logger.info(f"  测试集: {test_val:.4f}")
                logger.info(f"  差异 (训练-测试): {diff:.4f}")
                
                # 过拟合检测
                if diff > 0.10:
                    logger.warning(f"  ⚠️  警告: 存在明显过拟合！差异超过10%")
                elif diff > 0.05:
                    logger.warning(f"  ⚠️  注意: 存在轻微过拟合，差异超过5%")
                else:
                    logger.info(f"  ✓ 模型泛化能力良好，差异在5%以内")
        
        # 混淆矩阵比较
        logger.info(f"\n{'='*60}")
        logger.info("混淆矩阵比较")
        logger.info(f"{'='*60}")
        
        train_cm = train_results['confusion_matrix']
        test_cm = test_results['confusion_matrix']
        
        logger.info(f"\n训练集混淆矩阵:")
        logger.info(f"                    预测未存活  预测存活")
        logger.info(f"实际未存活 (TN=0)    {train_cm[0,0]:>6}    {train_cm[0,1]:>6}")
        logger.info(f"实际存活   (TP=1)    {train_cm[1,0]:>6}    {train_cm[1,1]:>6}")
        
        logger.info(f"\n测试集混淆矩阵:")
        logger.info(f"                    预测未存活  预测存活")
        logger.info(f"实际未存活 (TN=0)    {test_cm[0,0]:>6}    {test_cm[0,1]:>6}")
        logger.info(f"实际存活   (TP=1)    {test_cm[1,0]:>6}    {test_cm[1,1]:>6}")
        
        self.train_test_comparison = {
            'train_results': train_results,
            'test_results': test_results,
            'diff_results': diff_results
        }
        
        return self.train_test_comparison
    
    def analyze_feature_importance(self, feature_names, plot=True, top_n=10):
        """
        分析特征重要性
        
        参数:
            feature_names: 特征名称列表
            plot: 是否绘制图表
            top_n: 显示前N个最重要的特征
        
        返回:
            特征重要性DataFrame
        """
        if self.model is None:
            raise ValueError("模型未设置，请先调用set_model()或在初始化时传入模型")
        
        if not hasattr(self.model, 'feature_importances_'):
            raise ValueError("模型没有feature_importances_属性")
        
        logger.info(f"\n{'='*60}")
        logger.info("特征重要性分析")
        logger.info(f"{'='*60}")
        
        # 获取特征重要性
        importance = self.model.feature_importances_
        
        # 创建DataFrame
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importance,
            'Importance_Percent': importance * 100
        }).sort_values(by='Importance', ascending=False)
        
        # 添加累积重要性
        importance_df['Cumulative_Importance'] = importance_df['Importance_Percent'].cumsum()
        
        logger.info(f"\n所有特征重要性（按重要性排序）:")
        logger.info(importance_df.to_string(index=False))
        
        # 显示前N个最重要的特征
        logger.info(f"\n前 {top_n} 个最重要的特征:")
        top_features = importance_df.head(top_n)
        logger.info(top_features.to_string(index=False))
        
        # 计算累计重要性达到80%所需的特征数
        features_for_80pct = importance_df[importance_df['Cumulative_Importance'] <= 80].shape[0] + 1
        logger.info(f"\n达到80%累计重要性需要 {features_for_80pct} 个特征")
        
        # 保存结果
        self.feature_importance_df = importance_df
        
        # 绘制图表
        if plot:
            try:
                self._plot_feature_importance(importance_df, top_n)
            except Exception as e:
                logger.warning(f"无法绘制特征重要性图表: {e}")
        
        return importance_df
    
    def _plot_feature_importance(self, importance_df, top_n=10):
        """
        绘制特征重要性图表
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # 子图1: 前N个特征重要性（横向柱状图）
        top_features = importance_df.head(top_n)
        
        axes[0].barh(range(len(top_features)), top_features['Importance_Percent'], 
                     color='steelblue', edgecolor='black')
        axes[0].set_yticks(range(len(top_features)))
        axes[0].set_yticklabels(top_features['Feature'])
        axes[0].invert_yaxis()  # 反转y轴，最重要的在上面
        axes[0].set_xlabel('重要性 (%)')
        axes[0].set_title(f'Top {top_n} 特征重要性')
        axes[0].grid(axis='x', linestyle='--', alpha=0.7)
        
        # 子图2: 累计重要性曲线
        axes[1].plot(range(1, len(importance_df) + 1), 
                     importance_df['Cumulative_Importance'], 
                     marker='o', color='coral', linewidth=2)
        axes[1].axhline(y=80, color='red', linestyle='--', alpha=0.5, label='80% 线')
        axes[1].axhline(y=90, color='orange', linestyle='--', alpha=0.5, label='90% 线')
        axes[1].set_xlabel('特征数量 (按重要性排序)')
        axes[1].set_ylabel('累计重要性 (%)')
        axes[1].set_title('特征重要性累计曲线')
        axes[1].legend()
        axes[1].grid(True, linestyle='--', alpha=0.7)
        
        plt.tight_layout()
        
        # 保存图表
        output_path = 'feature_importance.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"特征重要性图表已保存到: {output_path}")
        plt.close()
    
    def plot_learning_curve(self, X, y, cv=5, train_sizes=np.linspace(0.1, 1.0, 10)):
        """
        绘制学习曲线，分析偏差和方差
        
        参数:
            X: 特征矩阵
            y: 标签
            cv: 交叉验证折数
            train_sizes: 训练样本比例
        """
        if self.model is None:
            raise ValueError("模型未设置，请先调用set_model()或在初始化时传入模型")
        
        logger.info("\n绘制学习曲线...")
        
        try:
            # 计算学习曲线
            train_sizes, train_scores, val_scores = learning_curve(
                self.model, X, y, cv=cv, train_sizes=train_sizes,
                scoring='accuracy', n_jobs=-1
            )
            
            # 计算均值和标准差
            train_mean = np.mean(train_scores, axis=1)
            train_std = np.std(train_scores, axis=1)
            val_mean = np.mean(val_scores, axis=1)
            val_std = np.std(val_scores, axis=1)
            
            # 绘制
            plt.figure(figsize=(10, 6))
            plt.plot(train_sizes, train_mean, 'o-', color='blue', label='训练得分')
            plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                           alpha=0.15, color='blue')
            plt.plot(train_sizes, val_mean, 'o-', color='green', label='验证得分')
            plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, 
                           alpha=0.15, color='green')
            
            plt.xlabel('训练样本数量')
            plt.ylabel('准确率')
            plt.title('学习曲线')
            plt.legend(loc='best')
            plt.grid(True, linestyle='--', alpha=0.7)
            
            # 分析偏差和方差
            final_train_score = train_mean[-1]
            final_val_score = val_mean[-1]
            gap = final_train_score - final_val_score
            
            logger.info(f"\n学习曲线分析:")
            logger.info(f"最终训练准确率: {final_train_score:.4f}")
            logger.info(f"最终验证准确率: {final_val_score:.4f}")
            logger.info(f"训练-验证差距: {gap:.4f}")
            
            if gap > 0.15:
                logger.warning("⚠️  高方差（过拟合）: 训练得分远高于验证得分")
                logger.info("建议: 增加正则化、减少模型复杂度、增加训练数据")
            elif final_train_score < 0.7:
                logger.warning("⚠️  高偏差（欠拟合）: 训练得分较低")
                logger.info("建议: 增加模型复杂度、添加更多特征、减少正则化")
            else:
                logger.info("✓ 模型拟合良好")
            
            # 保存图表
            output_path = 'learning_curve.png'
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"学习曲线图表已保存到: {output_path}")
            plt.close()
            
        except Exception as e:
            logger.warning(f"无法绘制学习曲线: {e}")
    
    def generate_evaluation_report(self, output_path='evaluation_report.txt'):
        """
        生成完整的评估报告并保存到文件
        
        参数:
            output_path: 输出文件路径
        """
        report_lines = []
        report_lines.append("="*70)
        report_lines.append("决策树模型评估报告")
        report_lines.append("="*70)
        report_lines.append("")
        
        # 添加各数据集评估结果
        for dataset_name, results in self.evaluation_results.items():
            report_lines.append("="*70)
            report_lines.append(f"{dataset_name} 评估结果")
            report_lines.append("="*70)
            
            # 主要指标
            report_lines.append(f"\n【主要评估指标】")
            report_lines.append(f"准确率 (Accuracy):    {results.get('accuracy', 'N/A'):.4f}")
            report_lines.append(f"精确率 (Precision):   {results.get('precision', 'N/A'):.4f}")
            report_lines.append(f"召回率 (Recall):      {results.get('recall', 'N/A'):.4f}")
            report_lines.append(f"F1分数 (F1-Score):    {results.get('f1', 'N/A'):.4f}")
            report_lines.append(f"ROC AUC:              {results.get('roc_auc', 'N/A'):.4f}")
            report_lines.append(f"真负率 (Specificity): {results.get('specificity', 'N/A'):.4f}")
            
            # 混淆矩阵
            if 'confusion_matrix' in results:
                cm = results['confusion_matrix']
                report_lines.append(f"\n【混淆矩阵】")
                report_lines.append(f"{'':<20} 预测未存活  预测存活")
                report_lines.append(f"实际未存活 (TN=0)    {cm[0,0]:>6}    {cm[0,1]:>6}")
                report_lines.append(f"实际存活   (TP=1)    {cm[1,0]:>6}    {cm[1,1]:>6}")
                
                if all(k in results for k in ['tn', 'fp', 'fn', 'tp']):
                    report_lines.append(f"\n【详细指标】")
                    report_lines.append(f"真负例 (TN): {results['tn']}")
                    report_lines.append(f"假正例 (FP): {results['fp']}")
                    report_lines.append(f"假负例 (FN): {results['fn']}")
                    report_lines.append(f"真正例 (TP): {results['tp']}")
                    report_lines.append(f"假正率 (FPR): {results.get('fpr', 'N/A'):.4f}")
                    report_lines.append(f"假负率 (FNR): {results.get('fnr', 'N/A'):.4f}")
            
            report_lines.append("")
        
        # 添加训练集-测试集比较
        if hasattr(self, 'train_test_comparison'):
            report_lines.append("="*70)
            report_lines.append("训练集 vs 测试集 性能比较（过拟合检测）")
            report_lines.append("="*70)
            
            diff = self.train_test_comparison['diff_results']
            for metric, values in diff.items():
                report_lines.append(f"\n{metric.upper()}:")
                report_lines.append(f"  训练集: {values['train']:.4f}")
                report_lines.append(f"  测试集: {values['test']:.4f}")
                report_lines.append(f"  差异: {values['difference']:.4f}")
                
                if values['difference'] > 0.10:
                    report_lines.append(f"  ⚠️  警告: 存在明显过拟合！")
                elif values['difference'] > 0.05:
                    report_lines.append(f"  ⚠️  注意: 存在轻微过拟合")
                else:
                    report_lines.append(f"  ✓ 模型泛化能力良好")
            
            report_lines.append("")
        
        # 添加特征重要性
        if hasattr(self, 'feature_importance_df'):
            report_lines.append("="*70)
            report_lines.append("特征重要性分析")
            report_lines.append("="*70)
            report_lines.append("")
            report_lines.append(self.feature_importance_df.to_string(index=False))
            report_lines.append("")
        
        # 保存到文件
        report_content = "\n".join(report_lines)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        logger.info(f"评估报告已保存到: {output_path}")
        return report_content


if __name__ == "__main__":
    # 测试模型评估
    from data_loader import load_titanic_data
    from data_preprocessing import DataPreprocessor
    from model_training import DecisionTreeTrainer
    
    # 加载数据
    train_df, test_df = load_titanic_data()
    
    # 创建预处理对象
    preprocessor = DataPreprocessor()
    
    # 准备训练数据
    X, y = preprocessor.prepare_features(
        train_df, target_col='Survived', encoding_type='label', is_train=True
    )
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y, test_size=0.2)
    
    # 训练模型（带过拟合防止）
    trainer = DecisionTreeTrainer()
    trainer.train_with_overfitting_prevention(
        X_train, y_train, X_test, y_test, use_grid_search=True, cv=3
    )
    
    # 评估模型
    evaluator = ModelEvaluator(trainer.model)
    
    # 比较训练集和测试集
    evaluator.compare_train_test(X_train, y_train, X_test, y_test)
    
    # 分析特征重要性
    feature_names = preprocessor.get_feature_names()
    importance_df = evaluator.analyze_feature_importance(feature_names, plot=False)
    
    # 生成评估报告
    evaluator.generate_evaluation_report('test_evaluation_report.txt')
