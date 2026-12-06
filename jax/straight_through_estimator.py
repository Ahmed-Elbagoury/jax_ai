import jax
import jax.numpy as jnp

def ste_fake_quantize(x: jax.Array, scale: float, qmin: int, qmax: int, cotangent: jax.Array) -> dict:
    """
    Returns a dict with float32 values and grads, both shaped like x.
    """
    @jax.custom_vjp
    def f(x):
        return scale * jnp.clip(jnp.round(x/scale), qmin, qmax)

    def f_fwd(x):
        return f(x), x
    
    def f_bwd(res, c):
        x = res/scale
        grad_x = jnp.where(((x >= qmin) & (x <= qmax)), c, 0)
        return (grad_x,)

    f.defvjp(f_fwd, f_bwd)
    
    y, pullback = jax.vjp(f, x)
    (grad_x,) = pullback(cotangent)
    return {
        "values": y,
        "grads": grad_x
    }
