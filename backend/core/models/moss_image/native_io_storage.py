"""Owned temporary packets for bounded-memory offline CPU calibration."""
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def _owned_packet(value):
    if torch.is_tensor(value):
        if value.device.type!='cpu':raise ValueError('Native IO storage requires CPU tensors')
        value=value.detach()
        # torch.save otherwise includes the full storage behind a cropped tensor.
        if not value.is_contiguous() or value.storage_offset() or value.untyped_storage().nbytes()!=value.numel()*value.element_size():
            value=value.clone(memory_format=torch.contiguous_format)
        return value
    if isinstance(value,dict):return {key:_owned_packet(item) for key,item in value.items()}
    if isinstance(value,list):return [_owned_packet(item) for item in value]
    if isinstance(value,tuple):return tuple(_owned_packet(item) for item in value)
    return value


class PacketSequence(Sequence):
    def __init__(self, storage, entries=(), *, normalize=False):
        self.storage=storage
        self.entries=list(entries)
        self.normalize=normalize

    def __len__(self):return len(self.entries)

    def __getitem__(self,index):
        if isinstance(index,slice):return PacketSequence(self.storage,self.entries[index],normalize=self.normalize)
        path,sigma,seed=self.entries[index]
        self.storage.check()
        packet=torch.load(path,map_location='cpu',weights_only=True)
        if sigma is not None:
            self.storage.check()
            clean=packet['clean']
            noise=torch.randn(clean.shape,generator=torch.Generator('cpu').manual_seed(seed),dtype=torch.float32)
            packet=dict(state=clean*(1-sigma)+noise*sigma,timestep=torch.tensor([sigma*1000]),text=packet['text'],mask=packet['mask'])
        if self.normalize:
            packet=dict(state=packet['state'].detach().float(),text=packet['text'].detach(),
                timestep=torch.as_tensor(packet['timestep'],dtype=torch.float32).reshape(-1),
                mask=None if packet.get('mask') is None else packet['mask'].detach())
        return packet

    def append(self,value):
        self.entries.append((self.storage.save(value),None,None))

    def add_case(self,path,sigma,seed):self.entries.append((path,sigma,seed))


class NativeIOStorage:
    def __init__(self,parent,*,cancel_check=None):
        self._temporary=TemporaryDirectory(prefix='.moss-native-io-',dir=parent)
        self.root=Path(self._temporary.name)
        self._count=0
        self.check=(lambda:None) if cancel_check is None else cancel_check

    def __enter__(self):return self

    def __exit__(self,*args):self._temporary.cleanup()

    def sequence(self):return PacketSequence(self)

    def save(self,value):
        self.check()
        path=self.root/f'{self._count:08d}.pt';self._count+=1
        torch.save(_owned_packet(value),path)
        self.check()
        return path
