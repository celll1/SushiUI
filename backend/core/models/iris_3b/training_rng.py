"""Checkpoint RNG for Iris noise, timestep and randomized trunk training."""
import torch


def capture(device):
    device=torch.device(device)
    return dict(version=1,cpu=torch.random.get_rng_state().tolist(),
                cuda=torch.cuda.get_rng_state(device).tolist() if device.type=='cuda' else None)


def restore(saved,device):
    if not isinstance(saved,dict) or set(saved)!={'version','cpu','cuda'} or type(saved['version']) is not int or saved['version']!=1:
        raise ValueError('Invalid Iris stochastic-depth RNG record')
    def decode(values):
        if not isinstance(values,list) or not values or any(type(v) is not int or not 0<=v<=255 for v in values):
            raise ValueError('Invalid Iris stochastic-depth RNG bytes')
        return torch.tensor(values,dtype=torch.uint8)
    cpu=decode(saved['cpu'])
    cuda=decode(saved['cuda']) if saved['cuda'] is not None else None
    device=torch.device(device)
    try:
        torch.Generator(device='cpu').set_state(cpu)
        if device.type=='cuda':
            if cuda is None:raise ValueError('Iris stochastic-depth CUDA RNG is missing')
            torch.Generator(device=device).set_state(cuda)
    except RuntimeError as error:
        raise ValueError('Incompatible Iris stochastic-depth RNG state') from error
    torch.random.set_rng_state(cpu)
    if device.type=='cuda':torch.cuda.set_rng_state(cuda,device)
