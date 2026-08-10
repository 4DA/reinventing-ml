# Sine MLP

A small Julia MLP that learns `sin(x)` with manual forward/backward passes and full-batch gradient descent. It checks selected gradients, displays the result, and saves it as `mlp_sin.png`.

```bash
julia -e 'using Pkg; Pkg.add("Plots")'
julia -L main.jl
```

![Sine MLP prediction](mlp_sin.png)
