"""主程序：启动优化循环"""

import argparse
from dotenv import load_dotenv
load_dotenv()  # 加载环境变量
import logging
from pathlib import Path
from .llm_agent import LLMAgent
from .optimizer import MolecularOptimizer
from .utils import setup_logger, save_trajectory


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='LLM驱动的分子图编辑优化')
    parser.add_argument('--smiles', type=str, required=True, help='初始SMILES字符串')
    parser.add_argument('--model', type=str, default='gpt-4', help='LLM模型名称')
    parser.add_argument('--target', type=str, default='qed', help='目标性质')
    parser.add_argument('--iterations', type=int, default=10, help='最大迭代次数')
    parser.add_argument('--output', type=str, default='output.csv', help='输出文件路径')
    parser.add_argument('--log-level', type=str, default='INFO', 
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='日志级别')
    
    args = parser.parse_args()
    
    # 设置日志
    log_level = getattr(logging, args.log_level)
    logger = setup_logger(level=log_level)
    
    logger.info("=" * 60)
    logger.info("LLM-GraphEditToolkit 分子优化")
    logger.info("=" * 60)
    logger.info(f"初始SMILES: {args.smiles}")
    logger.info(f"模型: {args.model}")
    logger.info(f"目标性质: {args.target}")
    logger.info(f"最大迭代次数: {args.iterations}")
    
    # 初始化LLM代理
    try:
        llm_agent = LLMAgent(model=args.model)
        logger.info("LLM代理初始化成功")
    except Exception as e:
        logger.error(f"LLM代理初始化失败: {e}")
        return
    
    # 初始化优化器
    optimizer = MolecularOptimizer(
        llm_agent=llm_agent,
        target_property=args.target,
        max_iterations=args.iterations
    )
    
    # 执行优化
    try:
        result = optimizer.optimize(args.smiles)
        
        # 保存轨迹
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_trajectory(result['trajectory'], str(output_path))
        logger.info(f"\n优化轨迹已保存到: {output_path}")
        
        # 打印结果摘要
        logger.info("\n" + "=" * 60)
        logger.info("优化结果摘要")
        logger.info("=" * 60)
        logger.info(f"初始SMILES: {result['initial_smiles']}")
        logger.info(f"初始{args.target}: {result['initial_score']:.4f}")
        logger.info(f"最佳SMILES: {result['best_smiles']}")
        logger.info(f"最佳{args.target}: {result['best_score']:.4f}")
        logger.info(f"改进: {result['best_score'] - result['initial_score']:.4f}")
        
    except Exception as e:
        logger.error(f"优化过程出错: {e}", exc_info=True)


if __name__ == '__main__':
    main()