import jax
import jax.numpy as jnp

def per_example_clipped_gradient(params: dict, x: jax.Array, y: jax.Array, max_norm: float) -> dict:
    """
    Returns a dict with the averaged clipped grads (keys w and b) and the float32 per-example norms.
    """
    def loss(params, x_i, y_i):
        return 0.5 * ((x_i @ params['w'] + params['b'] - y_i) ** 2)

    grad_batch = jax.vmap(jax.grad(loss), in_axes=(None, 0, 0))
    grad_per_example = grad_batch(params, x, y)

    def norm_vec(vec):
        return jnp.sum(vec**2, axis=-1)

    norm = jnp.sqrt(norm_vec(grad_per_example['w']) + grad_per_example['b']**2) # This is (N,) vector

    scale = jnp.maximum(1, norm/max_norm)
    grad_per_example['w'] = grad_per_example['w'] / scale[:, None]
    grad_per_example['b'] = grad_per_example['b'] / scale
    return {
        'grads': {
            'w': jnp.mean(grad_per_example['w'], axis=0), 
            'b': jnp.mean(grad_per_example['b'], axis=0)},
        'norms': norm}
