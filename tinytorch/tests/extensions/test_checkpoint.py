import numpy as np
from tinytorch.core.tensor import Tensor
from tinytorch.core.layers import Linear
from tinytorch.extensions.checkpoint import checkpoint

def test_activation_checkpointing():
    def my_block(x):
        a = x * Tensor(np.array([2.0], dtype=np.float32))
        b = a + Tensor(np.array([3.0], dtype=np.float32))
        return b
        
    x = Tensor(np.array([1.5], dtype=np.float32), requires_grad=True)
    out = checkpoint(my_block, x)
    
    # Forward check
    assert np.allclose(out.data, [6.0])
    
    # Backward check
    out.backward(Tensor(np.array([1.0], dtype=np.float32)))
    assert np.allclose(x.grad, [2.0])


def test_checkpoint_first_block_fed_raw_data_still_trains():
    """The segment's own weights must get gradients when its input needs none."""
    layer = Linear(3, 2)
    x = Tensor(np.array([[1.0, 2.0, 3.0]], dtype=np.float32))

    layer.forward(x).sum().backward()
    expected = [np.array(p.grad) for p in layer.parameters()]
    for p in layer.parameters():
        p.grad = None

    checkpoint(layer.forward, x).sum().backward()
    for p, want in zip(layer.parameters(), expected):
        assert p.grad is not None, "a checkpointed first block silently stopped training"
        assert np.allclose(p.grad, want)


def test_checkpoint_multi_input():
    def two_inputs(a, b):
        return a * b + a

    x = Tensor(np.array([2.0, 3.0], dtype=np.float32), requires_grad=True)
    y = Tensor(np.array([4.0, 5.0], dtype=np.float32), requires_grad=True)
    z = checkpoint(two_inputs, x, y)

    assert np.allclose(z.data, [10.0, 18.0])
    z.backward(Tensor(np.array([1.0, 1.0], dtype=np.float32)))
    assert np.allclose(x.grad, [5.0, 6.0])
    assert np.allclose(y.grad, [2.0, 3.0])

