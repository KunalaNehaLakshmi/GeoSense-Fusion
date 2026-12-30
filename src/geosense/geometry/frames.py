from __future__ import annotations
import numpy as np

class FrameGraph:
    """Explicit rigid transforms. add_transform(parent, child, T_parent_child)."""
    def __init__(self): self.transforms={}
    def add_transform(self,parent,child,T):
        T=np.asarray(T,dtype=float)
        if T.shape!=(4,4) or not np.allclose(T[3],[0,0,0,1]): raise ValueError('Expected homogeneous 4x4 transform')
        if not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-4): raise ValueError('Rotation must be orthonormal')
        self.transforms[(parent,child)]=T
    def transform(self,points,source,target):
        p=np.asarray(points,dtype=float); one=p.ndim==1
        p=p.reshape(-1,3); T=self._resolve(target,source)
        q=(T@np.c_[p,np.ones(len(p))].T).T[:,:3]
        return q[0] if one else q
    def _resolve(self,target,source):
        if source==target:return np.eye(4)
        graph={}
        for (a,b),T in self.transforms.items(): graph.setdefault(b,[]).append((a,T)); graph.setdefault(a,[]).append((b,np.linalg.inv(T)))
        stack=[(source,np.eye(4))]; seen=set()
        while stack:
            node,Tnode=stack.pop()
            if node==target:return Tnode
            if node in seen:continue
            seen.add(node)
            for nxt,Tnext in graph.get(node,[]):
                if nxt not in seen: stack.append((nxt,Tnext@Tnode))
        raise KeyError(f'No transform path {source} -> {target}')
