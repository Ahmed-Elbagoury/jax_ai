import jax
import jax.numpy as jnp

def ema_scan(values: jax.Array, decay: jax.Array) -> dict:
    """
    Returns a dict with final_state of shape (D,) and corrected of shape (T, D), both float32.
    """

    def avg_fn(cur_avg, x):
        new_avg = decay * cur_avg + (1-decay) * x
        return new_avg, new_avg

    D = values.shape[-1]
    final_output, moving_avg = jax.lax.scan(avg_fn, jnp.zeros(D), values)

    indices = jnp.arange(moving_avg.shape[0])
    corrected = jax.vmap(lambda i, m: m /(1 - jnp.power(decay, (i+1))))(indices, moving_avg)

    return {
        "final_state": final_output,
        "corrected": corrected
    }
