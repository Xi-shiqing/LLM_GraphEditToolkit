"""RDKit 图编辑操作封装（add/remove/replace...）"""

from typing import Optional
from rdkit import Chem
from rdkit.Chem import RWMol


class GraphEditor:
    """分子图编辑器"""
    
    def __init__(self, smiles: str):
        """初始化编辑器
        
        Args:
            smiles: 初始SMILES字符串
        """
        self.mol = Chem.MolFromSmiles(smiles)
        if self.mol is None:
            raise ValueError(f"无效的SMILES: {smiles}")
        self.rwmol = RWMol(self.mol)
    
    def add_atom(self, atom_symbol: str, neighbor_idx: Optional[int] = None, 
                 bond_type: str = 'SINGLE') -> str:
        """添加原子
        
        Args:
            atom_symbol: 原子符号（如'C', 'N', 'O'）
            neighbor_idx: 连接的邻居原子索引
            bond_type: 键类型（SINGLE, DOUBLE, TRIPLE, AROMATIC）
            
        Returns:
            新的SMILES字符串
        """
        atom = Chem.Atom(atom_symbol)
        new_idx = self.rwmol.AddAtom(atom)
        
        if neighbor_idx is not None:
            bond_type_map = {
                'SINGLE': Chem.BondType.SINGLE,
                'DOUBLE': Chem.BondType.DOUBLE,
                'TRIPLE': Chem.BondType.TRIPLE,
                'AROMATIC': Chem.BondType.AROMATIC
            }
            self.rwmol.AddBond(new_idx, neighbor_idx, bond_type_map.get(bond_type, Chem.BondType.SINGLE))
        
        return self.get_smiles()
    
    def remove_atom(self, atom_idx: int) -> str:
        """删除原子
        
        Args:
            atom_idx: 原子索引
            
        Returns:
            新的SMILES字符串
        """
        self.rwmol.RemoveAtom(atom_idx)
        return self.get_smiles()
    
    def add_bond(self, atom_idx1: int, atom_idx2: int, bond_type: str = 'SINGLE') -> str:
        """添加化学键
        
        Args:
            atom_idx1: 第一个原子索引
            atom_idx2: 第二个原子索引
            bond_type: 键类型
            
        Returns:
            新的SMILES字符串
        """
        bond_type_map = {
            'SINGLE': Chem.BondType.SINGLE,
            'DOUBLE': Chem.BondType.DOUBLE,
            'TRIPLE': Chem.BondType.TRIPLE,
            'AROMATIC': Chem.BondType.AROMATIC
        }
        self.rwmol.AddBond(atom_idx1, atom_idx2, bond_type_map.get(bond_type, Chem.BondType.SINGLE))
        return self.get_smiles()
    
    def remove_bond(self, atom_idx1: int, atom_idx2: int) -> str:
        """删除化学键
        
        Args:
            atom_idx1: 第一个原子索引
            atom_idx2: 第二个原子索引
            
        Returns:
            新的SMILES字符串
        """
        self.rwmol.RemoveBond(atom_idx1, atom_idx2)
        return self.get_smiles()
    
    def replace_atom(self, atom_idx: int, new_atom_symbol: str) -> str:
        """替换原子
        
        Args:
            atom_idx: 原子索引
            new_atom_symbol: 新原子符号
            
        Returns:
            新的SMILES字符串
        """
        atom = self.rwmol.GetAtomWithIdx(atom_idx)
        atom.SetAtomicNum(Chem.Atom(new_atom_symbol).GetAtomicNum())
        return self.get_smiles()
    
    def change_bond(self, atom_idx1: int, atom_idx2: int, new_bond_type: str) -> str:
        """改变键类型
        
        Args:
            atom_idx1: 第一个原子索引
            atom_idx2: 第二个原子索引
            new_bond_type: 新键类型
            
        Returns:
            新的SMILES字符串
        """
        bond = self.rwmol.GetBondBetweenAtoms(atom_idx1, atom_idx2)
        if bond is None:
            raise ValueError(f"原子 {atom_idx1} 和 {atom_idx2} 之间不存在键")
        
        bond_type_map = {
            'SINGLE': Chem.BondType.SINGLE,
            'DOUBLE': Chem.BondType.DOUBLE,
            'TRIPLE': Chem.BondType.TRIPLE,
            'AROMATIC': Chem.BondType.AROMATIC
        }
        bond.SetBondType(bond_type_map.get(new_bond_type, Chem.BondType.SINGLE))
        return self.get_smiles()
    
    def get_smiles(self) -> str:
        """获取当前分子的SMILES字符串"""
        try:
            mol = self.rwmol.GetMol()
            Chem.SanitizeMol(mol)
            return Chem.MolToSmiles(mol)
        except:
            return None


def apply_edit_operation(smiles: str, operation: str, params: dict) -> Optional[str]:
    """应用图编辑操作
    
    Args:
        smiles: 原始SMILES字符串
        operation: 操作类型
        params: 操作参数
        
    Returns:
        编辑后的SMILES字符串，如果失败返回None
    """
    try:
        editor = GraphEditor(smiles)
        
        if operation == 'add_atom':
            return editor.add_atom(params['atom'], params.get('neighbor_idx'), params.get('bond_type', 'SINGLE'))
        elif operation == 'remove_atom':
            return editor.remove_atom(params['atom_idx'])
        elif operation == 'add_bond':
            return editor.add_bond(params['atom_idx1'], params['atom_idx2'], params.get('bond_type', 'SINGLE'))
        elif operation == 'remove_bond':
            return editor.remove_bond(params['atom_idx1'], params['atom_idx2'])
        elif operation == 'replace_atom':
            return editor.replace_atom(params['atom_idx'], params['new_atom'])
        elif operation == 'change_bond':
            return editor.change_bond(params['atom_idx1'], params['atom_idx2'], params['new_bond_type'])
        else:
            raise ValueError(f"未知的操作类型: {operation}")
    except Exception as e:
        print(f"编辑操作失败: {e}")
        return None