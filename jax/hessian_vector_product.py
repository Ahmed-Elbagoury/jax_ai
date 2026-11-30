import jax
import jax.numpy as jnp

def hessian_vector_product(w: jax.Array, v: jax.Array, x: jax.Array, y: jax.Array, alpha: float) -> jax.Array:
    """
    Returns the float32 Hessian-vector product of shape (D,).
    """
    def f(w):
        logits = x @ w # N*D X D*1 = N X 1

        softplust_output = jax.nn.softplus(logits) # N * 1
        summation = jnp.mean(softplust_output - y * logits)
        return summation + (jnp.sum(w**4) * alpha / 4)
        
    _, hvp = jax.jvp(jax.grad(f),(w, ) , (v,))
    return hvp
