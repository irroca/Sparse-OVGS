"""Exercise gsplat rasterization, autograd and visibility lifting on GPU."""
import torch
from gsplat import rasterization

device='cuda'
def t(x):
    return torch.tensor(x, device=device, dtype=torch.float32)
means=t([[0,0,2],[0,0,3]]).requires_grad_()
colors=t([[1,0,0],[0,1,0]]).requires_grad_()
rgb, a, _ = rasterization(means, t([[1,0,0,0]]*2), t([[.2,.2,.2]]*2),
    t([.9,.9]), colors, torch.eye(4, device=device)[None],
    t([[[32,0,16],[0,32,16],[0,0,1]]]),32,32,packed=False)
rgb.sum().backward()
assert (colors.grad[0] > colors.grad[1]).all()
assert torch.allclose(colors.grad[:,0].sum(),a.sum(),atol=2e-3)
assert torch.isfinite(means.grad).all()
print(torch.__version__, torch.cuda.get_device_name(), 'occlusion gradients', colors.grad[:,0].tolist())
