"""性质计算：QED, MolWt, logP, SA 等"""

from typing import Dict
from rdkit import Chem
from rdkit.Chem import Descriptors, QED
from rdkit.Chem import rdMolDescriptors


def calculate_properties(smiles: str) -> Dict[str, float]:
    """计算分子的多种性质
    
    Args:
        smiles: SMILES字符串
        
    Returns:
        包含各种性质的字典
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    properties = {
        'qed': QED.qed(mol),
        'mol_wt': Descriptors.MolWt(mol),
        'logp': Descriptors.MolLogP(mol),
        'tpsa': Descriptors.TPSA(mol),
        'num_h_donors': Descriptors.NumHDonors(mol),
        'num_h_acceptors': Descriptors.NumHAcceptors(mol),
        'num_rotatable_bonds': Descriptors.NumRotatableBonds(mol),
        'num_aromatic_rings': rdMolDescriptors.CalcNumAromaticRings(mol),
    }
    
    # 尝试计算合成可达性分数（需要额外的包）
    try:
        from rdkit.Chem import SA_Score
        properties['sa_score'] = SA_Score.sascorer.calculateScore(mol)
    except ImportError:
        properties['sa_score'] = None
    
    return properties


def evaluate_molecule(smiles: str, target_property: str = 'qed') -> float:
    """评估分子的目标性质
    
    Args:
        smiles: SMILES字符串
        target_property: 目标性质名称
        
    Returns:
        目标性质的值
    """
    properties = calculate_properties(smiles)
    if properties is None:
        return -1.0
    return properties.get(target_property, -1.0)