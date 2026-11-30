import jax
import jax.numpy as jnp

def hessian_vector_product(w: jax.Array, v: jax.Array, x: jax.Array, y: jax.Array, alpha: float) -> jax.Array:
    """
    Returns the float32 Hessian-vector product of shape (D,).
    """
    def f(w):
        x_weighted = x @ w # N*D X D*1 = N X 1

        softplust_output = jax.nn.softplus(x_weighted) # N * 1
        # y_n x_n ==> 1 X D. For all rows it should be N *D
        # broadcasting is aplied when we do y*x this gives N * D
        # y_n x_n . w ==> 1 X D * D * 1 = 1 for one row. Summation is equivilant to jnp.sum() 
        summation = jnp.sum(softplust_output - (y[:, None] * x) @ w)
        summation /= x.shape[0]
        return summation + (jnp.sum(w**4) * alpha / 4)
        
    _, hvp = jax.jvp(jax.grad(f),(w, ) , (v,))
    return hvp
