import jax
import jax.numpy as jnp

def spectral_norm(w: jax.Array, v0: jax.Array, num_iters: jax.Array) -> dict:
    """
    Returns a dict with sigma of shape (), u of shape (M,) and v of shape (N,), all float32.
    """
    def step(i, state):
        _, _, v = state
        u = w  @ v 
        sigma = jnp.linalg.norm(u)
        u = u / sigma
        new_v = w.T @ u
        new_v = new_v / jnp.linalg.norm(new_v)
        return (sigma, u, new_v)

    
    _, _, v = jax.lax.fori_loop(0, num_iters, step, (0, jnp.zeros(w.shape[0]), v0/jnp.linalg.norm(v0)))
    
    u = w@v
    sigma = jnp.linalg.norm(u)
    u = u / sigma
    
    return {
        "sigma": sigma,
        "u": u,
        "v": v
    }
    
