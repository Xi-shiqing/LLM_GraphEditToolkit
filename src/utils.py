"""工具函数：SMILES清洗、日志、保存轨迹"""

import logging
from typing import List, Dict, Any
import pandas as pd
from rdkit import Chem


def setup_logger(name: str = "llm_graph_edit", level: int = logging.INFO) -> logging.Logger:
    """设置日志记录器"""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


def clean_smiles(smiles: str) -> str:
    """清洗和标准化SMILES字符串"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def save_trajectory(trajectory: List[Dict[str, Any]], output_path: str):
    """保存优化轨迹到CSV文件"""
    df = pd.DataFrame(trajectory)
    df.to_csv(output_path, index=False)