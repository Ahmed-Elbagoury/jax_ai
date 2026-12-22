import jax
import jax.numpy as jnp

def pairwise_metrics(a: jax.Array, b: jax.Array) -> dict:
    """
    Returns a dict with sq_dist and cosine, both float32 arrays of shape (N, M).
    """
    # jnp.linalg.norm(
    def euclidian_dist(x, y):
        return jnp.sum(jnp.pow(x - y, 2))

    def cos_sim(x, y):
        dot = jnp.dot(x, y)
        x_norm = jnp.linalg.norm(x)
        y_norm = jnp.linalg.norm(y)
        return dot / (jnp.maximum(x_norm * y_norm, 1e-8))

    a = jnp.asarray(a, dtype = jnp.float32)
    b = jnp.asarray(b, dtype = jnp.float32)
    
    euclidian = jax.vmap(jax.vmap(euclidian_dist, in_axes= (None, 0)), in_axes=(0, None))
    cos = jax.vmap(jax.vmap(cos_sim, in_axes= (None, 0)), in_axes=(0, None))

    return {"sq_dist": euclidian(a, b), "cosine": cos(a, b)}

