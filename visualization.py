import numpy as np
import logging
from sklearn.tree import (
    plot_tree, export_text, export_graphviz, _tree
)
import matplotlib.pyplot as plt
import pandas as pd
from collections import defaultdict

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TreeVisualizer:
    """
    决策树可视化类，提供多种可视化方式
    """
    
    def __init__(self, model=None):
        self.model = model
    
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
    
    def export_tree_text(self, feature_names=None, class_names=None, max_depth=None):
        """
        导出决策树的文本表示
        
        参数:
            feature_names: 特征名称列表
            class_names: 类别名称列表
            max_depth: 显示的最大深度
        
        返回:
            决策树文本表示字符串
        """
        self._check_model()
        
        logger.info("生成决策树文本表示...")
        
        # 使用sklearn的export_text
        text_representation = export_text(
            self.model,
            feature_names=feature_names,
            max_depth=max_depth,
            spacing=3,
            decimals=2
        )
        
        return text_representation
    
    def plot_tree(self, feature_names=None, class_names=None, max_depth=None,
                  filled=True, rounded=True, proportion=True, 
                  impurity=True, node_ids=True,
                  figsize=(20, 12), dpi=100,
                  save_path='decision_tree.png', show=False):
        """
        绘制决策树图形
        
        参数:
            feature_names: 特征名称列表
            class_names: 类别名称列表
            max_depth: 显示的最大深度
            filled: 是否填充节点颜色
            rounded: 是否圆角矩形
            proportion: 是否显示比例而不是绝对值
            impurity: 是否显示不纯度
            node_ids: 是否显示节点ID
            figsize: 图形大小
            dpi: 分辨率
            save_path: 保存路径
            show: 是否显示图形
        
        返回:
            matplotlib图形对象
        """
        self._check_model()
        
        logger.info("生成决策树图形...")
        logger.info(f"树深度: {self.model.get_depth()}")
        logger.info(f"叶节点数: {self.model.get_n_leaves()}")
        
        # 创建图形
        plt.figure(figsize=figsize, dpi=dpi)
        
        # 绘制树
        try:
            plot_tree(
                self.model,
                feature_names=feature_names,
                class_names=class_names,
                max_depth=max_depth,
                filled=filled,
                rounded=rounded,
                proportion=proportion,
                impurity=impurity,
                node_ids=node_ids,
                fontsize=8
            )
            
            plt.title('决策树结构', fontsize=14, fontweight='bold')
            plt.tight_layout()
            
            # 保存图形
            if save_path:
                plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
                logger.info(f"决策树图形已保存到: {save_path}")
            
            if show:
                plt.show()
            
            return plt.gcf()
            
        except Exception as e:
            logger.warning(f"绘制决策树图形失败: {e}")
            logger.info("尝试简化图形...")
            
            # 尝试简化绘制
            plt.figure(figsize=figsize, dpi=dpi)
            plot_tree(
                self.model,
                feature_names=feature_names,
                class_names=class_names,
                max_depth=min(max_depth, 3) if max_depth else 3,  # 限制深度
                filled=filled,
                rounded=rounded,
                proportion=proportion,
                impurity=False,
                node_ids=False,
                fontsize=6
            )
            
            plt.title('决策树结构（简化版）', fontsize=14, fontweight='bold')
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
                logger.info(f"简化版决策树图形已保存到: {save_path}")
            
            if show:
                plt.show()
            
            return plt.gcf()
        finally:
            if not show:
                plt.close()
    
    def export_graphviz(self, feature_names=None, class_names=None,
                        filled=True, rounded=True, special_characters=True,
                        output_file='decision_tree.dot'):
        """
        导出决策树为Graphviz DOT格式
        
        参数:
            feature_names: 特征名称列表
            class_names: 类别名称列表
            filled: 是否填充节点颜色
            rounded: 是否圆角矩形
            special_characters: 是否处理特殊字符
            output_file: 输出文件路径
        
        返回:
            DOT格式字符串
        """
        self._check_model()
        
        logger.info("导出决策树为Graphviz DOT格式...")
        
        dot_data = export_graphviz(
            self.model,
            out_file=output_file,
            feature_names=feature_names,
            class_names=class_names,
            filled=filled,
            rounded=rounded,
            special_characters=special_characters
        )
        
        logger.info(f"决策树DOT文件已保存到: {output_file}")
        logger.info("\n使用Graphviz将DOT文件转换为PNG:")
        logger.info(f"  dot -Tpng {output_file} -o decision_tree_viz.png")
        
        return dot_data
    
    def extract_decision_rules(self, feature_names=None, class_names=None):
        """
        从决策树中提取可解释的决策规则
        
        参数:
            feature_names: 特征名称列表
            class_names: 类别名称列表
        
        返回:
            决策规则列表
        """
        self._check_model()
        
        logger.info("从决策树中提取决策规则...")
        
        tree_ = self.model.tree_
        
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(tree_.n_features)]
        
        if class_names is None:
            class_names = [f'class_{i}' for i in range(self.model.n_classes_)]
        
        # 获取节点信息
        feature = tree_.feature
        threshold = tree_.threshold
        value = tree_.value
        impurity = tree_.impurity
        children_left = tree_.children_left
        children_right = tree_.children_right
        
        # 递归遍历树
        def recurse(node, depth, path):
            rules = []
            
            # 检查是否是叶节点
            if children_left[node] == _tree.TREE_UNDEFINED:
                # 叶节点，生成规则
                class_idx = np.argmax(value[node])
                class_name = class_names[class_idx]
                samples = int(np.sum(value[node]))
                confidence = value[node][0][class_idx] / samples
                
                rule = {
                    'node_id': node,
                    'path': ' & '.join(path) if path else 'True',
                    'predicted_class': class_name,
                    'class_index': class_idx,
                    'samples': samples,
                    'confidence': confidence,
                    'impurity': impurity[node]
                }
                rules.append(rule)
                
            else:
                # 非叶节点，递归遍历左右子树
                name = feature_names[feature[node]]
                thresh = threshold[node]
                
                # 左子树（<= threshold）
                left_path = path + [f'{name} <= {thresh:.3f}']
                rules.extend(recurse(children_left[node], depth + 1, left_path))
                
                # 右子树（> threshold）
                right_path = path + [f'{name} > {thresh:.3f}']
                rules.extend(recurse(children_right[node], depth + 1, right_path))
            
            return rules
        
        rules = recurse(0, 0, [])
        
        # 按置信度排序
        rules = sorted(rules, key=lambda x: x['confidence'], reverse=True)
        
        logger.info(f"\n共提取 {len(rules)} 条决策规则:")
        
        # 显示前10条规则
        for i, rule in enumerate(rules[:10], 1):
            logger.info(f"\n规则 {i}:")
            logger.info(f"  IF {rule['path']}")
            logger.info(f"  THEN 预测类别: {rule['predicted_class']}")
            logger.info(f"  覆盖样本数: {rule['samples']}")
            logger.info(f"  置信度: {rule['confidence']:.2%}")
        
        if len(rules) > 10:
            logger.info(f"\n... 还有 {len(rules) - 10} 条规则")
        
        self.decision_rules = rules
        return rules
    
    def analyze_tree_structure(self, feature_names=None):
        """
        分析决策树的结构
        
        参数:
            feature_names: 特征名称列表
        
        返回:
            结构分析字典
        """
        self._check_model()
        
        logger.info("\n分析决策树结构...")
        
        tree_ = self.model.tree_
        
        # 基本统计
        depth = self.model.get_depth()
        n_leaves = self.model.get_n_leaves()
        n_nodes = tree_.node_count
        
        # 特征使用次数
        feature_usage = defaultdict(int)
        for node_idx in range(n_nodes):
            if tree_.feature[node_idx] != _tree.TREE_UNDEFINED:
                feature_idx = tree_.feature[node_idx]
                feature_usage[feature_idx] += 1
        
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(len(feature_usage))]
        
        # 转换为特征名称
        feature_usage_named = {}
        for idx, count in feature_usage.items():
            if idx < len(feature_names):
                name = feature_names[idx]
            else:
                name = f'feature_{idx}'
            feature_usage_named[name] = count
        
        # 按使用次数排序
        feature_usage_sorted = sorted(
            feature_usage_named.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # 计算每层节点数
        level_nodes = {}
        
        def count_levels(node, level):
            if level not in level_nodes:
                level_nodes[level] = 0
            level_nodes[level] += 1
            
            if tree_.children_left[node] != _tree.TREE_UNDEFINED:
                count_levels(tree_.children_left[node], level + 1)
                count_levels(tree_.children_right[node], level + 1)
        
        count_levels(0, 0)
        
        # 结果汇总
        analysis = {
            'max_depth': depth,
            'n_leaves': n_leaves,
            'n_nodes': n_nodes,
            'nodes_per_level': level_nodes,
            'feature_usage': feature_usage_named,
            'feature_usage_sorted': feature_usage_sorted
        }
        
        # 输出分析结果
        logger.info(f"\n决策树结构分析:")
        logger.info(f"  最大深度: {depth}")
        logger.info(f"  叶节点数: {n_leaves}")
        logger.info(f"  总节点数: {n_nodes}")
        
        logger.info(f"\n  每层节点数:")
        for level, count in sorted(level_nodes.items()):
            logger.info(f"    第 {level} 层: {count} 个节点")
        
        logger.info(f"\n  特征使用次数（按使用次数排序）:")
        for name, count in feature_usage_sorted:
            logger.info(f"    {name}: {count} 次")
        
        self.structure_analysis = analysis
        return analysis
    
    def plot_decision_boundary(self, X, y, feature_indices=(0, 1),
                                feature_names=None, class_names=None,
                                grid_resolution=0.02, figsize=(10, 8),
                                save_path='decision_boundary.png', show=False):
        """
        绘制两个特征的决策边界（高维数据降维可视化）
        
        参数:
            X: 特征矩阵
            y: 标签
            feature_indices: 要使用的两个特征的索引
            feature_names: 特征名称
            class_names: 类别名称
            grid_resolution: 网格分辨率
            figsize: 图形大小
            save_path: 保存路径
            show: 是否显示图形
        """
        self._check_model()
        
        logger.info(f"绘制特征 {feature_indices} 的决策边界...")
        
        # 提取指定的两个特征
        X_2d = X[:, feature_indices]
        
        # 重新训练一个只使用这两个特征的模型（用于绘制决策边界）
        from sklearn.tree import DecisionTreeClassifier
        
        # 使用相同的参数
        params = self.model.get_params()
        model_2d = DecisionTreeClassifier(**params)
        model_2d.fit(X_2d, y)
        
        # 创建网格
        x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
        y_min, y_max = X_2d[:, 1].min() - 1, X_2d[:, 1].max() + 1
        xx, yy = np.meshgrid(
            np.arange(x_min, x_max, grid_resolution),
            np.arange(y_min, y_max, grid_resolution)
        )
        
        # 预测网格上的每个点
        Z = model_2d.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        # 创建图形
        plt.figure(figsize=figsize)
        
        # 绘制决策边界
        plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
        
        # 绘制样本点
        if class_names is None:
            class_names = ['Class 0', 'Class 1']
        
        # 为每个类别绘制不同颜色的点
        for i, class_name in enumerate(class_names):
            mask = y == i
            plt.scatter(
                X_2d[mask, 0], X_2d[mask, 1],
                label=class_name,
                alpha=0.8,
                edgecolors='k',
                s=50
            )
        
        # 设置标签和标题
        if feature_names and len(feature_names) >= 2:
            plt.xlabel(feature_names[feature_indices[0]])
            plt.ylabel(feature_names[feature_indices[1]])
        else:
            plt.xlabel(f'Feature {feature_indices[0]}')
            plt.ylabel(f'Feature {feature_indices[1]}')
        
        plt.title('决策边界可视化（使用两个特征）')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        # 保存
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"决策边界图已保存到: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
        
        return plt.gcf()
    
    def generate_visualization_report(self, feature_names=None, class_names=None,
                                       output_path='visualization_report.txt'):
        """
        生成可视化报告
        
        参数:
            feature_names: 特征名称列表
            class_names: 类别名称列表
            output_path: 输出文件路径
        """
        self._check_model()
        
        report_lines = []
        report_lines.append("="*70)
        report_lines.append("决策树可视化报告")
        report_lines.append("="*70)
        report_lines.append("")
        
        # 1. 结构分析
        report_lines.append("-"*70)
        report_lines.append("1. 决策树结构分析")
        report_lines.append("-"*70)
        
        analysis = self.analyze_tree_structure(feature_names)
        report_lines.append(f"\n最大深度: {analysis['max_depth']}")
        report_lines.append(f"叶节点数: {analysis['n_leaves']}")
        report_lines.append(f"总节点数: {analysis['n_nodes']}")
        
        report_lines.append(f"\n每层节点数:")
        for level, count in sorted(analysis['nodes_per_level'].items()):
            report_lines.append(f"  第 {level} 层: {count} 个节点")
        
        report_lines.append(f"\n特征使用次数:")
        for name, count in analysis['feature_usage_sorted']:
            report_lines.append(f"  {name}: {count} 次")
        
        # 2. 决策规则
        report_lines.append("\n" + "-"*70)
        report_lines.append("2. 决策规则（按置信度排序）")
        report_lines.append("-"*70)
        
        rules = self.extract_decision_rules(feature_names, class_names)
        
        for i, rule in enumerate(rules, 1):
            report_lines.append(f"\n规则 {i}:")
            report_lines.append(f"  IF {rule['path']}")
            report_lines.append(f"  THEN 预测: {rule['predicted_class']}")
            report_lines.append(f"  样本数: {rule['samples']}, 置信度: {rule['confidence']:.2%}")
        
        # 3. 文本表示
        report_lines.append("\n" + "-"*70)
        report_lines.append("3. 决策树文本表示")
        report_lines.append("-"*70)
        
        text_repr = self.export_tree_text(feature_names, class_names, max_depth=5)
        report_lines.append("\n" + text_repr)
        
        # 保存到文件
        report_content = "\n".join(report_lines)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        logger.info(f"可视化报告已保存到: {output_path}")
        return report_content


if __name__ == "__main__":
    # 测试可视化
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
    
    # 获取特征名称
    feature_names = preprocessor.get_feature_names()
    
    # 训练简单模型（限制深度以便可视化）
    trainer = DecisionTreeTrainer()
    trainer.create_base_model(
        max_depth=4,
        min_samples_split=10,
        min_samples_leaf=5
    )
    trainer.train(X, y)
    
    # 创建可视化器
    visualizer = TreeVisualizer(trainer.model)
    
    # 文本表示
    print("\n" + "="*60)
    print("决策树文本表示")
    print("="*60)
    text_repr = visualizer.export_tree_text(
        feature_names=feature_names,
        class_names=['未存活', '存活']
    )
    print(text_repr)
    
    # 提取决策规则
    print("\n" + "="*60)
    print("决策规则")
    print("="*60)
    rules = visualizer.extract_decision_rules(
        feature_names=feature_names,
        class_names=['未存活', '存活']
    )
    
    # 结构分析
    print("\n" + "="*60)
    print("结构分析")
    print("="*60)
    analysis = visualizer.analyze_tree_structure(feature_names=feature_names)
    
    # 生成报告
    visualizer.generate_visualization_report(
        feature_names=feature_names,
        class_names=['未存活', '存活'],
        output_path='test_visualization_report.txt'
    )
    
    # 尝试绘制图形
    try:
        visualizer.plot_tree(
            feature_names=feature_names,
            class_names=['未存活', '存活'],
            save_path='test_decision_tree.png'
        )
    except Exception as e:
        print(f"绘制图形失败: {e}")
