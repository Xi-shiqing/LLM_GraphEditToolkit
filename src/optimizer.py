"""优化循环逻辑"""

import logging
from typing import List, Dict, Any, Optional
from .llm_agent import LLMAgent
from .graph_ops import apply_edit_operation
from .oracle import calculate_properties, evaluate_molecule
from .utils import clean_smiles

logger = logging.getLogger(__name__)

class MolecularOptimizer:
    """分子优化器"""
    
    def __init__(self, llm_agent: LLMAgent, target_property: str ='qed',
                 max_iterations: int = 10):
        """初始化优化器
        
        Args:
            llm_agent: LLM代理
            target_property: 目标性质
            max_iterations: 最大迭代次数
        """
        self.llm_agent = llm_agent
        self.target_property = target_property
        self.max_iterations = max_iterations
        self.trajectory = []
    
    def optimize(self, initial_smiles: str) -> Dict[str, Any]:
        """执行优化循环
        
        Args:
            initial_smiles: 初始SMILES字符串
            
        Returns:
            包含最佳分子和优化轨迹的字典
        """
        current_smiles = clean_smiles(initial_smiles)
        if current_smiles is None:
            raise ValueError(f"无效的初始SMILES: {initial_smiles}")
        
        best_smiles = current_smiles
        best_score = evaluate_molecule(current_smiles, self.target_property)
        
        logger.info(f"开始优化，初始SMILES: {current_smiles}")
        logger.info(f"初始{self.target_property}: {best_score:.4f}")
        
        # 记录初始状态
        self._record_step(0, current_smiles, best_score, None, "initial")
        
        for iteration in range(1, self.max_iterations + 1):
            logger.info(f"\n--- 迭代 {iteration}/{self.max_iterations} ---")
            
            # 获取当前性质
            properties = calculate_properties(current_smiles)
            if properties is None:
                logger.warning(f"无法计算性质，跳过迭代 {iteration}")
                continue
            
            # 获取LLM建议
            try:
                suggestion = self.llm_agent.generate_edit_suggestion(
                    current_smiles, properties, self.target_property
                )
                operation = suggestion.get('operation')
                params = suggestion.get('params')
                reasoning = suggestion.get('reasoning', '')
                
                logger.info(f"LLM建议: {operation} - {reasoning}")
                logger.info(f"参数: {params}")
                
            except Exception as e:
                logger.error(f"获取LLM建议失败: {e}")
                continue
            
            # 应用图编辑操作
            new_smiles = apply_edit_operation(current_smiles, operation, params)
            
            if new_smiles is None:
                logger.warning(f"编辑操作失败，保持当前分子")
                self._record_step(iteration, current_smiles, 
                                evaluate_molecule(current_smiles, self.target_property),
                                suggestion, "failed")
                continue
            
            # 评估新分子
            new_score = evaluate_molecule(new_smiles, self.target_property)
            logger.info(f"新分子SMILES: {new_smiles}")
            logger.info(f"新{self.target_property}: {new_score:.4f}")
            
            # 更新最佳分子
            if new_score > best_score:
                best_score = new_score
                best_smiles = new_smiles
                logger.info(f"✓ 找到更好的分子！")
                status = "improved"
            else:
                logger.info(f"✗ 性质未改善")
                status = "worse"
            
            # 记录步骤
            self._record_step(iteration, new_smiles, new_score, suggestion, status)
            
            # 更新当前分子（可选择是否接受较差的结果）
            current_smiles = new_smiles
        logger.info(f"\n优化完成！")
        logger.info(f"最佳SMILES: {best_smiles}")
        logger.info(f"最佳{self.target_property}: {best_score:.4f}")
        
        return {
            'best_smiles': best_smiles,
            'best_score': best_score,
            'initial_smiles': initial_smiles,
            'initial_score': evaluate_molecule(initial_smiles, self.target_property),
            'trajectory': self.trajectory
        }
    
    def _record_step(self, iteration: int, smiles: str, score: float,
                     suggestion: Optional[Dict[str, Any]], status: str):
        """记录优化步骤"""
        step = {
            'iteration': iteration,
            'smiles': smiles,
            f'{self.target_property}': score,
            'status': status
        }
        
        if suggestion:
            step['operation'] = suggestion.get('operation')
            step['params'] = str(suggestion.get('params'))
            step['reasoning'] = suggestion.get('reasoning', '')
        
        self.trajectory.append(step)