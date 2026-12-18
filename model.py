"""
Build an MLP in JAX from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - make_prng_key
import jax
import jax.numpy as jnp


def make_prng_key(seed):
    return jax.random.PRNGKey(seed)
    pass

# Step 2 - split_prng_key
import jax

def split_prng_key(key, num):
    return jax.random.split(key,num)
    pass

# Step 3 - sample_normal_matrix
import jax
import jax.numpy as jnp

def sample_normal_matrix(key, shape) -> jnp.ndarray:
    return jax.random.normal(key,shape)
    # TODO: return a jnp array of the given shape with i.i.d. N(0,1) samples drawn from key
    pass

# Step 4 - sample_input_features
import jax
import jax.numpy as jnp

def sample_input_features(key, batch_size, num_features) -> jnp.ndarray:
    return sample_normal_matrix(key,(batch_size,num_features))
    pass

# Step 5 - assign_class_labels
def assign_class_labels(inputs, num_classes) -> jnp.ndarray:
    return jnp.argmax(inputs[:,:num_classes],axis = 1).astype(jnp.int32)
    pass

# Step 6 - one_hot_encode_labels
def one_hot_encode_labels(labels, num_classes) -> jnp.ndarray:
    return jax.nn.one_hot(labels,num_classes,dtype=jnp.float32)
    pass

# Step 7 - init_linear_layer
import jax
import jax.numpy as jnp

def init_linear_layer(key, in_dim, out_dim, scale=0.1) -> dict[str,jnp.ndarray]:
    weights = sample_normal_matrix(key,(in_dim,out_dim))*scale
    biases = jnp.zeros((out_dim,),dtype = weights.dtype)
    return {"W" : weights, 
            "b": biases}
    pass

# Step 8 - init_mlp_params
def init_mlp_params(key, layer_sizes, scale=0.1):
   num_layers = len(layer_sizes)-1
   subkeys = split_prng_key(key,num_layers)
   params: list[dict[str,jnp.ndarray]] = []
   for layer_indx in range(num_layers):
        in_dim = layer_sizes[layer_indx]
        out_dim = layer_sizes[layer_indx+1]
        layer_params = init_linear_layer(subkeys[layer_indx],in_dim,out_dim,scale)
        params.append(layer_params)
   return params
pass

# Step 9 - linear_forward
def linear_forward(x, layer_params):
    weights = layer_params["W"]
    biases = layer_params["b"]
    return x@weights + biases
    pass

# Step 10 - relu_activation
import jax.numpy as jnp


def relu_activation(x) -> jnp.ndarray:
    return jnp.maximum(x,0)
    pass

# Step 11 - softmax_probabilities
import jax.numpy as jnp

def softmax_probabilities(logits) -> jnp.ndarray:
    shift = logits - jnp.max(logits,axis=-1,keepdims=True)
    exp_shift = jnp.exp(shift)
    return ((exp_shift)/jnp.sum(exp_shift,axis=-1,keepdims=True))
    pass

# Step 12 - mlp_forward
def mlp_forward(params, x) -> jnp.ndarray:
    cur = x
    for layer_params in params[:-1]:
        cur = linear_forward(cur,layer_params)
        cur = relu_activation(cur)
    return linear_forward(cur,params[-1])
    pass

# Step 13 - log_softmax_logits
def log_softmax_logits(logits) -> jnp.ndarray:
    max_logits = jnp.max(logits, axis=-1, keepdims=True)
    shifted = logits - max_logits
    log_sum_exp = jnp.log(jnp.sum(jnp.exp(shifted), axis=-1, keepdims=True))
    return shifted - log_sum_exp
    pass

# Step 14 - cross_entropy_loss
def cross_entropy_loss(logits, one_hot_targets) -> jnp.ndarray:
    log_probs = log_softmax_logits(logits)
    per_sample_loss = -jnp.sum(one_hot_targets*log_probs,axis=-1)
    return jnp.mean(per_sample_loss)
    pass

# Step 15 - classification_accuracy
import jax.numpy as jnp

def classification_accuracy(logits, labels) -> jnp.ndarray:
    predictions = jnp.argmax(logits,axis=-1)
    correct = predictions ==labels
    return jnp.mean(correct.astype((jnp.float32)))
    pass

# Step 16 - loss_fn_of_params
import jax
import jax.numpy as jnp

def loss_fn_of_params(params, x, one_hot_targets) -> jnp.ndarray:
    logits = mlp_forward(params,x)
    return cross_entropy_loss(logits,one_hot_targets)
    pass

# Step 17 - compute_param_grads
import jax
import jax.numpy as jnp

def compute_param_grads(params, x, one_hot_targets) -> list[dict[str,jnp.ndarray]]:
    return jax.grad(loss_fn_of_params)(params,x,one_hot_targets)
    pass

# Step 18 - sgd_update_params
import jax
import jax.numpy as jnp

def sgd_update_params(params, grads, learning_rate) -> list[dict[str,jnp.ndarray]]:
    return jax.tree_util.tree_map(
        lambda p,g: p-learning_rate*g,params,grads,
    )
    pass

# Step 19 - training_step
import jax
import jax.numpy as jnp

def training_step(params, x, one_hot_targets, learning_rate) -> tuple[list[dict[str,jnp.ndarray]],jnp.ndarray]:
    loss = loss_fn_of_params(params,x,one_hot_targets)
    grads = compute_param_grads(params,x,one_hot_targets)
    new_params = sgd_update_params(params,grads,learning_rate)
    return new_params,loss
    
    pass

# Step 20 - train_mlp
def train_mlp(params, x, one_hot_targets, learning_rate, num_epochs):
    cur_params = params
    for _ in range(num_epochs):
        cur_params,_ = training_step(cur_params,x,one_hot_targets,learning_rate)
    return cur_params
    pass

# Step 21 - predict_classes
def predict_classes(params, x) -> jnp.ndarray:
    logits = mlp_forward(params,x)
    return jnp.argmax(logits,axis=-1).astype(jnp.int32)
    pass

