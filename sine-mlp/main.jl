# Trains a two-hidden-layer MLP to approximate sin(x) using manual backpropagation.
# Verifies selected gradients numerically, then plots and saves the learned function.

using LinearAlgebra
using Printf
using Plots

SZ     = 32    # number of neurons in layer
Ntrain = 128   # batch size
n      = 0.01   # learning rate

Nplot = 1000

# dense layer
# Rows of W    = number of neurons in the current layer.
# Columns of W = number of values entering each neuron.
mutable struct Dense
    W::Matrix{Float32}
    b::Vector{Float32}
end

function dense_init(rows, cols)::Dense
    W = 2f0 .* rand(Float32, rows, cols) .- 1f0
    b = zeros(Float32, rows)
    return Dense(W, b)
end 

# X is 1xN matrix that is batch of N independent samples
# in z1 each independent sample will be stored in column
#
# dense layer output (A1, Z1, A2, Z2, dZ2, etc)
# --
#                 sample 1   sample 2   ...   sample N
#                    ↓          ↓                 ↓

# neuron 1  →   [ z₁₁        z₁₂        ...     z₁N ]
# neuron 2  →   [ z₂₁        z₂₂        ...     z₂N ]
#    ...        [  ...        ...               ... ]
# neuron SZ →   [ zSZ,1      zSZ,2      ...   zSZ,N ]


# W2 (layer connection matrix)
# --
#                previous-layer neurons
#               1    2    3   ...  SZ
#               ↓    ↓    ↓         ↓

# current 1 →  [ •    •    •   ...   • ]
# current 2 →  [ •    •    •   ...   • ]
# current 3 →  [ •    •    •   ...   • ]
#    ...
# current SZ → [ •    •    •   ...   • ]
#               W₂


#
# W2​[j,i] = weight from neuron i in layer 1 to neuron j in layer 2​
# row of W2 = {incoming weights for neuron 2 of layer 2}
# column of W2 = {weights by which layer-1 neuron 2 feeds into every layer-2 neuron}

# forward pass
# --
# z1 = W1*X + b1
# a1 = tanh(z1)
# z2 = W2*a1 + b2
# a2 = tanh(z2)
# Ŷ = W3*a2 + b3

# dimensions
# --
# X:    1 × N

# W1:  SZ × 1
# B1:  SZ × 1
# A1:  SZ × N
# Z1:  SZ × N

# W2:  SZ × SZ
# B2:  SZ × 1
# Z2:  SZ × N
# A2:  SZ × N

# W3:   1 × SZ
# b3:   1 × 1 
#
# Ŷ:    1 × N
function forward(L1::Dense,
                 L2::Dense,
                 O::Dense,
                 X::Matrix{Float32})
    @assert size(X, 1) == size(L1.W, 2)
    @assert size(L1.W) == (SZ, 1) "L1.W must have dimensions SZ × 1"
    @assert size(L1.b) == (SZ,) "L1.b must have length SZ"
    @assert size(L2.W) == (SZ, SZ) "L2.W must have dimensions SZ × SZ"
    @assert size(L2.b) == (SZ,) "L2.b must have length SZ"
    @assert size(O.W) == (1, SZ) "O.W must have dimensions 1 × SZ"

    Z1 = L1.W * X .+ L1.b
    A1 = tanh.(Z1)
    Z2 = L2.W * A1 .+ L2.b
    A2 = tanh.(Z2)
    Ŷ = O.W * A2 .+ O.b
end

function mse_loss(Ŷ::AbstractMatrix{Float32},
                  Y::AbstractMatrix{Float32},
                  N::Int64)::Float32
    @assert size(Ŷ) == size(Y)

    return sum(x -> x*x, Ŷ .- Y) / (2.0 * N)
end

struct Gradients
    dW3::Matrix{Float32}
    dW2::Matrix{Float32}
    dW1::Matrix{Float32}
    dB3::Vector{Float32}
    dB2::Vector{Float32}
    dB1::Vector{Float32}
end

Gradients() = Gradients(
    zeros(Float32, 1, SZ),
    zeros(Float32, SZ, SZ),
    zeros(Float32, SZ, 1),
    zeros(Float32, 1),
    zeros(Float32, SZ),
    zeros(Float32, SZ),
)

function backward(L1::Dense,
                  L2::Dense,
                  O::Dense,
                  X::Matrix{Float32},
                  Ŷ::Matrix{Float32},
                  Y::Matrix{Float32})::Gradients
    @assert size(X, 1) == size(L1.W, 2)

    @assert size(L1.W) == (SZ, 1)
    @assert size(L1.b) == (SZ,)

    @assert size(L2.W) == (SZ, SZ)
    @assert size(L2.b) == (SZ,)

    @assert size(O.W) == (1, SZ)
    @assert size(O.b) == (1,)

    @assert size(Ŷ) == size(Y)
    @assert size(Y, 1) == size(O.W, 1)
    @assert size(X, 2) == size(Y, 2)

    N = size(X, 2)

    # part of forward that is needed for dZ2
    # TODO: cache the computations
    # --------------------------------------------------------------------------
    Z1 = L1.W * X .+ L1.b
    A1 = tanh.(Z1)
    Z2 = L2.W * A1 .+ L2.b
    A2 = tanh.(Z2)
    # --

    # computing gradients
    # dX means δL/δX

    # for every dense layer:
    # forward:
    # Z = W * A + b

    # backward:
    # dW = dZ * A'
    # db = sum(dZ over batch)
    # dA = W' * dZ
    # --------------------------------------------------------------------------

    dŶ = (Ŷ .- Y) / N       # size = (1, N)

    # ∇(L) with respect to A2 must have same size as A2: (SZ, N)
    dA2 = O.W' * dŶ         # size(dA2) = (SZ, 1)(1, N) = (SZ, N)

    # (tanh)' = 1 - (tanh)^2
    dZ2 = dA2 .* (1.0f0 .- A2.^2)

    # output layer
    # --
    dW3 = dŶ * A2'
    dB3 = [sum(dŶ)]

    # second layer
    # --
    # size(dW2) = SZ * SZ
    dW2 = dZ2 * A1'

    # in forward path the same b2[j] is added for neuron j to every sample k
    dB2 = [sum(dZ2[i, :]) for i in axes(dZ2, 1)]

    dA1 = L2.W' * dZ2
    dZ1 = dA1 .* (1.0f0 .- A1.^2)
    
    # first layer
    dW1 = dZ1 * X'
    dB1 = [sum(dZ1[i, :]) for i in axes(dZ1, 1)]

    return Gradients(dW3, dW2, dW1, dB3, dB2, dB1)
end

index_string(idx::Integer) = string(idx)
index_string(idx::CartesianIndex) = join(Tuple(idx), ",")

function verify_param!(L1::Dense,
                       L2::Dense,
                       O::Dense,
                       X::Matrix{Float32},
                       Y::Matrix{Float32},
                       param::AbstractArray{Float32},
                       grad::AbstractArray{Float32},
                       idx;
                       ε::Float32 = 1.0f-3,
                       name::AbstractString = "param")
    original = param[idx]

    loss_plus, loss_minus = try
        param[idx] = original + ε
        Ŷplus = forward(L1, L2, O, X)
        plus = mse_loss(Ŷplus, Y, size(X, 2))

        param[idx] = original - ε
        Ŷminus = forward(L1, L2, O, X)
        minus = mse_loss(Ŷminus, Y, size(X, 2))

        (plus, minus)
    finally
        param[idx] = original
    end

    numeric = (loss_plus - loss_minus) / (2.0f0 * ε)
    analytic = grad[idx]

    @printf("%s[%s]: numeric = %.7f, analytic = %.7f, error = %.3e\n",
            name, index_string(idx), numeric, analytic, abs(numeric - analytic))

    return numeric
end

function verify_grad(L1::Dense,
                     L2::Dense,
                     O::Dense,
                     X::Matrix{Float32},
                     Y::Matrix{Float32},
                     grads::Gradients)
    checks = (
        ("W3", O.W,  grads.dW3, CartesianIndex(1, 3)),
        ("b3", O.b,  grads.dB3, 1),
        ("W2", L2.W, grads.dW2, CartesianIndex(3, 5)),
        ("b2", L2.b, grads.dB2, 4),
        ("W1", L1.W, grads.dW1, CartesianIndex(8, 1)),
        ("b1", L1.b, grads.dB1, 12),
    )

    for (name, param, grad, idx) in checks
        verify_param!(L1, L2, O, X, Y, param, grad, idx; name)
    end
end

# initialize layers
# --
L1 = dense_init(SZ, 1)
L2 = dense_init(SZ, SZ)
O = dense_init(1, SZ)

# Generate N evenly spaced values from -π to π.
# --
X = reshape(
    # Float32.(range(-π, π, length=Ntrain)),
    Float32.(range(-1.2π, 1.2π, length=Ntrain)),
    1,
    Ntrain,
)

# generate training data
# --
Y = sin.(X)

# training
# ------------------------------------------------------------------------------
global grads = Gradients()

for iter in 1:3000
    Ŷ = forward(L1, L2, O, X)
    loss = mse_loss(Ŷ, Y, Ntrain)

    global grads = backward(L1, L2, O, X, Ŷ, Y)

    O.W  .-= n .* grads.dW3
    L2.W .-= n .* grads.dW2
    L1.W .-= n .* grads.dW1

    O.b  .-= n .* grads.dB3
    L2.b .-= n .* grads.dB2
    L1.b .-= n .* grads.dB1
end

# evalutaion
# ------------------------------------------------------------------------------

# Recompute gradients at the final parameter values before checking them.
Ŷ = forward(L1, L2, O, X)
grads = backward(L1, L2, O, X, Ŷ, Y)

# compute central finite difference on loss function, estimating
# derivative of L with respect to a specific parameter
# δL/δw ≈ (L(w+ε) - L(w-ε)) / 2ε
# --
verify_grad(L1, L2, O, X, Y, grads)

# plot the prediction vs true function
# --
Xplot = reshape(
    Float32.(range(-2π, 2π, length=Nplot)),
    1,
    Nplot,
)

Ytrue = sin.(Xplot)
Ypred = forward(L1, L2, O, Xplot)
default(size = (1400, 900), dpi = 150)
p = plot(vec(Xplot), vec(Ytrue), label="sin(x)")
plot!(p, vec(Xplot), vec(Ypred), label="MLP")
display(p)
savefig(p, "mlp_sin.png")
