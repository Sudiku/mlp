# MLP in jAX to identify hand geastures.

Implement a multi-layer perceptron end-to-end in JAX, from PRNG key handling and parameter initialization to forward passes, loss, autodiff, and SGD training. By the end you'll have a fully working classifier trained with jax.grad and pure functional updates.

# Working of a MLP

A Multi Layer Perceptron is a neural network with a input layer and an output layer but inbetween these two layers lies the hiden layers which
activation functions are used to turn those layers into a single linear map. The network trains via backpropagation, adjusting weights and biases to minimize a loss function using optimizers such as stochastic gradient descent which is what has been used for this project.

# Advantage of using a MLP instead of a CNN

* CNN and MLPs do solve the same issues, but one of their differenciating factors is the fact that MLPs use less compute making it a better fit for smaller projects such as this with restricted inputs and outputs where in this case we are using it to clasify.
* CNNs are more Sensitive to change in surroundings causing spurious correlation as a vraible to be taken into consideration. To avoid this chosing a MLP makes more sense.

## How to run

```bash
python run.py
```

# Authors

Aman P Advani - @ VIT Mauritius B.E (Hons)
Yashadiitya Iyaani - @ Woxen Univeristy B.Des(Hons)


