import numpy as np
import logging
from sklearn.model_selection import (
    KFold, StratifiedKFold, cross_val_score, cross_validate,
    LeaveOneOut, RepeatedStratifiedKFold, ShuffleSplit,
    learning_curve, validation_curve
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class CrossValidator:
    """
    交叉验证类，提供多种交叉验证方法和结果分析
    """
    
    def __init__(self, model=None, random_state=42):
        self.model = model
        self.random_state = random_state
        self.cv_results = {}
    
    def set_model(self, model):
        """
        设置模型
        """
        self.model = model
    
    def _check_model(self):
        """
        检查模型是否已设置
        """
        if self.model is None:
            raise ValueError("模型未设置，请先调用set_model()或在初始化时传入模型")
    
    def k_fold_cv(self, X, y, n_splits=5, shuffle=True, scoring='accuracy', cv_splitter=None):
        """
        K折交叉验证
        
        参数:
            X: 特征矩阵
            y: 标签
            n_splits: 折数（当cv_splitter为None时使用）
            shuffle: 是否打乱数据（当cv_splitter为None时使用）
            scoring: 评分指标
            cv_splitter: 预定义的交叉验证分割器（如StratifiedKFold对象），
                         用于与网格搜索等共享同一套数据划分
        
        返回:
            交叉验证结果字典
        """
        self._check_model()
        
        if cv_splitter is not None:
            logger.info("\n使用预定义的交叉验证分割器执行K折交叉验证...")
            kf = cv_splitter
            # 尝试从分割器获取折数
            try:
                n_splits = kf.get_n_splits()
            except:
                pass
        else:
            logger.info(f"\n执行 {n_splits} 折交叉验证...")
            # 创建K折分割器
            kf = KFold(n_splits=n_splits, shuffle=shuffle, random_state=self.random_state if shuffle else None)
        
        # 执行交叉验证
        scores = cross_val_score(self.model, X, y, cv=kf, scoring=scoring, n_jobs=-1)
        
        # 计算统计信息
        mean_score = np.mean(scores)
        std_score = np.std(scores, ddof=1)  # 使用自由度n-1的样本标准差
        # 使用t分布计算置信区间（对于小样本更准确）
        # 自由度 = n_splits - 1
        confidence_interval = stats.t.interval(
            0.95, 
            df=n_splits - 1, 
            loc=mean_score, 
            scale=std_score / np.sqrt(n_splits)
        )
        
        # 记录结果
        results = {
            'method': f'{n_splits}-Fold CV',
            'scores': scores.tolist(),
            'mean': mean_score,
            'std': std_score,
            'min': np.min(scores),
            'max': np.max(scores),
            '95%_ci_lower': confidence_interval[0],
            '95%_ci_upper': confidence_interval[1],
            'n_splits': n_splits,
            'scoring': scoring
        }
        
        # 输出结果
        logger.info(f"各折得分: {scores}")
        logger.info(f"平均得分: {mean_score:.4f} (±{std_score:.4f})")
        logger.info(f"得分范围: [{np.min(scores):.4f}, {np.max(scores):.4f}]")
        logger.info(f"95% 置信区间: [{confidence_interval[0]:.4f}, {confidence_interval[1]:.4f}]")
        
        self.cv_results['k_fold'] = results
        return results
    
    def stratified_k_fold_cv(self, X, y, n_splits=5, scoring=['accuracy', 'precision', 'recall', 'f1', 'roc_auc'], cv_splitter=None):
        """
        分层K折交叉验证（保持每折中类别分布与整体一致）
        
        参数:
            X: 特征矩阵
            y: 标签
            n_splits: 折数（当cv_splitter为None时使用）
            scoring: 评分指标列表
            cv_splitter: 预定义的交叉验证分割器（如StratifiedKFold对象），
                         用于与网格搜索等共享同一套数据划分
        
        返回:
            交叉验证结果字典
        """
        self._check_model()
        
        if cv_splitter is not None:
            logger.info("\n使用预定义的交叉验证分割器执行分层K折交叉验证...")
            skf = cv_splitter
            # 尝试从分割器获取折数
            try:
                n_splits = skf.get_n_splits()
            except:
                pass
        else:
            logger.info(f"\n执行分层 {n_splits} 折交叉验证...")
            logger.info("(分层交叉验证保持每折中类别分布与整体一致，适合不平衡数据)")
            
            # 创建分层K折分割器
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        
        # 执行交叉验证（使用多个评分指标）
        cv_results = cross_validate(
            self.model, X, y, 
            cv=skf, 
            scoring=scoring,
            n_jobs=-1,
            return_train_score=True
        )
        
        # 整理结果
        results = {
            'method': f'Stratified {n_splits}-Fold CV',
            'n_splits': n_splits,
            'test_scores': {},
            'train_scores': {},
            'stats': {}
        }
        
        logger.info(f"\n各折测试集得分:")
        
        # 计算每个指标的统计信息
        for metric in scoring:
            test_scores = cv_results[f'test_{metric}']
            train_scores = cv_results[f'train_{metric}']
            
            # 测试集统计
            test_mean = np.mean(test_scores)
            test_std = np.std(test_scores)
            test_min = np.min(test_scores)
            test_max = np.max(test_scores)
            
            # 训练集统计
            train_mean = np.mean(train_scores)
            train_std = np.std(train_scores)
            
            # 计算过拟合程度
            overfit_gap = train_mean - test_mean
            
            results['test_scores'][metric] = test_scores.tolist()
            results['train_scores'][metric] = train_scores.tolist()
            results['stats'][metric] = {
                'test_mean': test_mean,
                'test_std': test_std,
                'test_min': test_min,
                'test_max': test_max,
                'train_mean': train_mean,
                'train_std': train_std,
                'overfit_gap': overfit_gap
            }
            
            # 输出
            logger.info(f"\n{metric.upper()}:")
            logger.info(f"  测试集: 平均={test_mean:.4f} (±{test_std:.4f}), 范围=[{test_min:.4f}, {test_max:.4f}]")
            logger.info(f"  训练集: 平均={train_mean:.4f} (±{train_std:.4f})")
            logger.info(f"  过拟合程度 (训练-测试): {overfit_gap:.4f}")
            
            if overfit_gap > 0.10:
                logger.warning(f"  ⚠️  警告: 存在明显过拟合！")
            elif overfit_gap > 0.05:
                logger.warning(f"  ⚠️  注意: 存在轻微过拟合")
        
        self.cv_results['stratified_k_fold'] = results
        return results
    
    def repeated_stratified_k_fold_cv(self, X, y, n_splits=5, n_repeats=10, scoring='accuracy'):
        """
        重复分层K折交叉验证（多次运行分层K折，每次使用不同的随机打乱）
        
        参数:
            X: 特征矩阵
            y: 标签
            n_splits: 每轮的折数
            n_repeats: 重复次数
            scoring: 评分指标
        
        返回:
            交叉验证结果字典
        """
        self._check_model()
        
        logger.info(f"\n执行重复分层 {n_splits} 折交叉验证 (重复{n_repeats}次)...")
        
        # 创建重复分层K折分割器
        rskf = RepeatedStratifiedKFold(
            n_splits=n_splits, 
            n_repeats=n_repeats, 
            random_state=self.random_state
        )
        
        # 执行交叉验证
        scores = cross_val_score(self.model, X, y, cv=rskf, scoring=scoring, n_jobs=-1)
        
        # 计算统计信息
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        
        # 按轮次分组
        rounds_scores = []
        for i in range(n_repeats):
            start = i * n_splits
            end = start + n_splits
            round_scores = scores[start:end]
            rounds_scores.append({
                'round': i + 1,
                'mean': np.mean(round_scores),
                'std': np.std(round_scores),
                'scores': round_scores.tolist()
            })
        
        results = {
            'method': f'Repeated Stratified {n_splits}-Fold CV (x{n_repeats})',
            'n_splits': n_splits,
            'n_repeats': n_repeats,
            'total_folds': n_splits * n_repeats,
            'all_scores': scores.tolist(),
            'rounds_scores': rounds_scores,
            'overall_mean': mean_score,
            'overall_std': std_score,
            'round_means': [r['mean'] for r in rounds_scores],
            'round_stds': [r['std'] for r in rounds_scores]
        }
        
        # 输出结果
        logger.info(f"\n总折数: {n_splits * n_repeats}")
        logger.info(f"整体平均得分: {mean_score:.4f} (±{std_score:.4f})")
        
        logger.info(f"\n各轮平均得分:")
        for i, round_data in enumerate(rounds_scores):
            logger.info(f"  第{i+1}轮: 平均={round_data['mean']:.4f} (±{round_data['std']:.4f})")
        
        # 轮间稳定性
        round_means = [r['mean'] for r in rounds_scores]
        round_std = np.std(round_means)
        logger.info(f"\n轮间标准差: {round_std:.6f}")
        if round_std < 0.01:
            logger.info("✓ 模型非常稳定")
        elif round_std < 0.03:
            logger.info("✓ 模型比较稳定")
        else:
            logger.warning("⚠️  模型稳定性一般，可能需要更多数据或调整")
        
        self.cv_results['repeated_stratified_k_fold'] = results
        return results
    
    def leave_one_out_cv(self, X, y, scoring='accuracy'):
        """
        留一法交叉验证（每次使用一个样本作为测试集，其余作为训练集）
        适合小数据集
        
        参数:
            X: 特征矩阵
            y: 标签
            scoring: 评分指标
        
        返回:
            交叉验证结果字典
        """
        self._check_model()
        
        n_samples = X.shape[0]
        logger.info(f"\n执行留一法交叉验证 (共{n_samples}个样本)...")
        
        # 创建留一法分割器
        loo = LeaveOneOut()
        
        # 执行交叉验证
        scores = cross_val_score(self.model, X, y, cv=loo, scoring=scoring, n_jobs=-1)
        
        # 计算统计信息
        accuracy = np.mean(scores)
        n_correct = np.sum(scores)
        n_wrong = n_samples - n_correct
        
        results = {
            'method': 'Leave-One-Out CV',
            'n_samples': n_samples,
            'scores': scores.tolist(),
            'accuracy': accuracy,
            'n_correct': int(n_correct),
            'n_wrong': int(n_wrong),
            'error_rate': 1 - accuracy
        }
        
        # 输出结果
        logger.info(f"正确分类: {n_correct}/{n_samples} ({accuracy*100:.2f}%)")
        logger.info(f"错误分类: {n_wrong}/{n_samples} ({(1-accuracy)*100:.2f}%)")
        
        self.cv_results['leave_one_out'] = results
        return results
    
    def shuffle_split_cv(self, X, y, n_splits=10, test_size=0.2, train_size=None, scoring='accuracy'):
        """
        随机打乱分割交叉验证（每次随机选择训练集和测试集）
        
        参数:
            X: 特征矩阵
            y: 标签
            n_splits: 分割次数
            test_size: 测试集比例
            train_size: 训练集比例
            scoring: 评分指标
        
        返回:
            交叉验证结果字典
        """
        self._check_model()
        
        logger.info(f"\n执行随机打乱分割交叉验证 ({n_splits}次分割)...")
        
        # 创建随机分割器
        ss = ShuffleSplit(
            n_splits=n_splits,
            test_size=test_size,
            train_size=train_size,
            random_state=self.random_state
        )
        
        # 执行交叉验证
        scores = cross_val_score(self.model, X, y, cv=ss, scoring=scoring, n_jobs=-1)
        
        # 计算统计信息
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        
        results = {
            'method': 'Shuffle-Split CV',
            'n_splits': n_splits,
            'test_size': test_size,
            'scores': scores.tolist(),
            'mean': mean_score,
            'std': std_score,
            'min': np.min(scores),
            'max': np.max(scores)
        }
        
        # 输出结果
        logger.info(f"测试集比例: {test_size*100}%")
        logger.info(f"各次得分: {scores}")
        logger.info(f"平均得分: {mean_score:.4f} (±{std_score:.4f})")
        logger.info(f"得分范围: [{np.min(scores):.4f}, {np.max(scores):.4f}]")
        
        self.cv_results['shuffle_split'] = results
        return results
    
    def validation_curve_analysis(self, X, y, param_name, param_range, scoring='accuracy', cv=5):
        """
        验证曲线分析（分析单个超参数对模型性能的影响）
        
        参数:
            X: 特征矩阵
            y: 标签
            param_name: 参数名称
            param_range: 参数范围
            scoring: 评分指标
            cv: 交叉验证折数
        
        返回:
            验证曲线结果字典
        """
        self._check_model()
        
        logger.info(f"\n执行验证曲线分析...")
        logger.info(f"参数: {param_name}")
        logger.info(f"参数范围: {param_range}")
        
        # 计算验证曲线
        train_scores, test_scores = validation_curve(
            self.model, X, y,
            param_name=param_name,
            param_range=param_range,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )
        
        # 计算统计信息
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        test_mean = np.mean(test_scores, axis=1)
        test_std = np.std(test_scores, axis=1)
        
        # 找到最佳参数值
        best_idx = np.argmax(test_mean)
        best_param = param_range[best_idx]
        best_score = test_mean[best_idx]
        
        results = {
            'method': 'Validation Curve',
            'param_name': param_name,
            'param_range': list(param_range),
            'train_scores': train_scores.tolist(),
            'test_scores': test_scores.tolist(),
            'train_mean': train_mean.tolist(),
            'train_std': train_std.tolist(),
            'test_mean': test_mean.tolist(),
            'test_std': test_std.tolist(),
            'best_param': best_param,
            'best_score': best_score
        }
        
        # 输出结果
        logger.info(f"\n各参数值得分:")
        for i, param in enumerate(param_range):
            logger.info(f"  {param_name}={param}: 训练={train_mean[i]:.4f}, 测试={test_mean[i]:.4f}")
        
        logger.info(f"\n最佳参数: {param_name}={best_param}")
        logger.info(f"最佳测试得分: {best_score:.4f}")
        
        # 分析过拟合
        for i, param in enumerate(param_range):
            gap = train_mean[i] - test_mean[i]
            if gap > 0.10:
                logger.warning(f"  {param_name}={param}: 过拟合严重 (差距={gap:.4f})")
        
        self.cv_results['validation_curve'] = results
        return results
    
    def plot_cv_results(self, save_path='cross_validation_results.png'):
        """
        绘制交叉验证结果
        
        参数:
            save_path: 保存路径
        """
        if not self.cv_results:
            logger.warning("没有交叉验证结果可绘制")
            return
        
        logger.info("\n绘制交叉验证结果...")
        
        # 确定子图数量
        n_plots = len(self.cv_results)
        if n_plots == 0:
            return
        
        # 创建图形
        fig, axes = plt.subplots(n_plots, 1, figsize=(12, 5 * n_plots))
        if n_plots == 1:
            axes = [axes]
        
        plot_idx = 0
        
        # 绘制K折交叉验证结果
        if 'k_fold' in self.cv_results:
            ax = axes[plot_idx]
            results = self.cv_results['k_fold']
            scores = results['scores']
            
            folds = range(1, len(scores) + 1)
            
            ax.bar(folds, scores, color='steelblue', edgecolor='black', alpha=0.7)
            ax.axhline(y=results['mean'], color='red', linestyle='--', 
                      label=f'平均: {results["mean"]:.4f}')
            ax.fill_between(folds, 
                           results['mean'] - results['std'],
                           results['mean'] + results['std'],
                           alpha=0.2, color='red', label='±1标准差')
            
            ax.set_xlabel('折数')
            ax.set_ylabel('得分')
            ax.set_title(f'{results["method"]} 结果')
            ax.legend()
            ax.grid(axis='y', linestyle='--', alpha=0.7)
            
            plot_idx += 1
        
        # 绘制度验证曲线
        if 'validation_curve' in self.cv_results:
            ax = axes[plot_idx]
            results = self.cv_results['validation_curve']
            
            param_range = results['param_range']
            train_mean = results['train_mean']
            train_std = results['train_std']
            test_mean = results['test_mean']
            test_std = results['test_std']
            
            ax.plot(param_range, train_mean, 'o-', color='blue', label='训练得分')
            ax.fill_between(param_range, 
                           np.array(train_mean) - np.array(train_std),
                           np.array(train_mean) + np.array(train_std),
                           alpha=0.15, color='blue')
            
            ax.plot(param_range, test_mean, 'o-', color='green', label='测试得分')
            ax.fill_between(param_range, 
                           np.array(test_mean) - np.array(test_std),
                           np.array(test_mean) + np.array(test_std),
                           alpha=0.15, color='green')
            
            # 标记最佳点
            best_idx = param_range.index(results['best_param'])
            ax.scatter([results['best_param']], [results['best_score']], 
                      color='red', s=100, zorder=5, 
                      label=f'最佳点: {results["best_param"]}')
            
            ax.set_xlabel(results['param_name'])
            ax.set_ylabel('得分')
            ax.set_title(f'验证曲线: {results["param_name"]}')
            ax.legend()
            ax.grid(True, linestyle='--', alpha=0.7)
            
            plot_idx += 1
        
        # 绘制重复交叉验证的轮次结果
        if 'repeated_stratified_k_fold' in self.cv_results:
            ax = axes[plot_idx]
            results = self.cv_results['repeated_stratified_k_fold']
            
            rounds = range(1, len(results['round_means']) + 1)
            means = results['round_means']
            stds = results['round_stds']
            
            ax.errorbar(rounds, means, yerr=stds, fmt='o-', color='purple', 
                       capsize=5, label='每轮平均得分')
            ax.axhline(y=results['overall_mean'], color='red', linestyle='--',
                      label=f'整体平均: {results["overall_mean"]:.4f}')
            
            ax.set_xlabel('轮次')
            ax.set_ylabel('得分')
            ax.set_title(f'{results["method"]} 结果')
            ax.legend()
            ax.grid(True, linestyle='--', alpha=0.7)
            
            plot_idx += 1
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"交叉验证结果图表已保存到: {save_path}")
        plt.close()
    
    def generate_cv_report(self, output_path='cross_validation_report.txt'):
        """
        生成交叉验证报告
        
        参数:
            output_path: 输出文件路径
        """
        if not self.cv_results:
            logger.warning("没有交叉验证结果可生成报告")
            return
        
        report_lines = []
        report_lines.append("="*70)
        report_lines.append("交叉验证报告")
        report_lines.append("="*70)
        report_lines.append("")
        
        for method_name, results in self.cv_results.items():
            report_lines.append("-"*70)
            report_lines.append(f"方法: {results.get('method', method_name)}")
            report_lines.append("-"*70)
            report_lines.append("")
            
            if 'mean' in results:
                report_lines.append(f"平均得分: {results['mean']:.4f}")
                report_lines.append(f"标准差: {results['std']:.4f}")
                report_lines.append(f"得分范围: [{results.get('min', 'N/A'):.4f}, {results.get('max', 'N/A'):.4f}]")
            
            if '95%_ci_lower' in results:
                report_lines.append(f"95% 置信区间: [{results['95%_ci_lower']:.4f}, {results['95%_ci_upper']:.4f}]")
            
            if 'stats' in results:
                report_lines.append("\n各指标统计:")
                for metric, stats in results['stats'].items():
                    report_lines.append(f"\n  {metric.upper()}:")
                    report_lines.append(f"    测试集平均: {stats['test_mean']:.4f} (±{stats['test_std']:.4f})")
                    report_lines.append(f"    训练集平均: {stats['train_mean']:.4f} (±{stats['train_std']:.4f})")
                    report_lines.append(f"    过拟合程度: {stats['overfit_gap']:.4f}")
            
            if 'overall_mean' in results:
                report_lines.append(f"\n整体平均得分: {results['overall_mean']:.4f} (±{results['overall_std']:.4f})")
                report_lines.append(f"总折数: {results['total_folds']}")
            
            if 'accuracy' in results:
                report_lines.append(f"\n准确率: {results['accuracy']:.4f}")
                report_lines.append(f"正确分类: {results['n_correct']}/{results['n_samples']}")
                report_lines.append(f"错误分类: {results['n_wrong']}/{results['n_samples']}")
                report_lines.append(f"错误率: {results['error_rate']:.4f}")
            
            if 'best_param' in results:
                report_lines.append(f"\n最佳参数: {results['param_name']}={results['best_param']}")
                report_lines.append(f"最佳测试得分: {results['best_score']:.4f}")
            
            report_lines.append("")
        
        # 保存到文件
        report_content = "\n".join(report_lines)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        logger.info(f"交叉验证报告已保存到: {output_path}")
        return report_content


if __name__ == "__main__":
    # 测试交叉验证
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
    
    # 训练简单模型
    trainer = DecisionTreeTrainer()
    trainer.create_base_model(max_depth=4)
    trainer.train(X, y)
    
    # 创建交叉验证器
    cv = CrossValidator(trainer.model)
    
    # K折交叉验证
    cv.k_fold_cv(X, y, n_splits=5)
    
    # 分层K折交叉验证
    cv.stratified_k_fold_cv(X, y, n_splits=5)
    
    # 验证曲线分析（以max_depth为例）
    from sklearn.tree import DecisionTreeClassifier
    model_for_vc = DecisionTreeClassifier(random_state=42)
    cv_vc = CrossValidator(model_for_vc)
    cv_vc.validation_curve_analysis(
        X, y, 
        param_name='max_depth',
        param_range=range(1, 11),
        cv=5
    )
    
    # 生成报告
    cv.generate_cv_report()
