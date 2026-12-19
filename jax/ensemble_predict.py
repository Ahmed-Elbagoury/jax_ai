import jax
import jax.numpy as jnp

def ensemble_predict(params: dict, x: jax.Array) -> dict:
    """
    Returns a dict with outputs of shape (M, N, O) and mean of shape (N, O), both float32.
    """
    def fwd(x, w1, b1, w2, b2):
        return jax.nn.relu(x @ w1 + b1) @ w2 + b2

    batch_output = jax.vmap(fwd, in_axes=(None, 0, 0, 0, 0))(x, ...params)
    return {
        "outputs": batch_output,
        "mean": jnp.mean(batch_output, axis = 0)
    }
