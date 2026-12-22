import jax
import jax.numpy as jnp

def ensemble_predict(params: dict, x: jax.Array) -> dict:
    """
    Returns a dict with outputs of shape (M, N, O) and mean of shape (N, O), both float32.
    """
    def fwd(x, params):
        return jax.nn.relu(x @ params["w1"] + params["b1"]) @ params["w2"] + params["b2"]

    batch_output = jax.vmap(fwd, in_axes=(None, 0))(x, params)
    return {
        "outputs": batch_output,
        "mean": jnp.mean(batch_output, axis = 0)
    }
