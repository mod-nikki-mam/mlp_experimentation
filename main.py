import numpy as np
from pathlib import Path

MODEL_FILE = Path("./mlp_model.npz")
LOG_FILE = Path("./model_log.txt")
EPOCHS = 1000
LEARNING_RATE = 0.1
LAYERS = [5, 10, 5, 10, 5]
TRAIN = True


def generate_data(num_samples, list_length):
    x = np.random.rand(num_samples, list_length)
    y = np.sort(x, axis=1)
    return x, y


def relu(v):
    return np.maximum(0, v)


def mse_loss(pred, target):
    return np.mean((pred - target) ** 2)


def relu_derivative(z):
    return (z > 0).astype(float)


def save_model(params, filepath):
    save_dict = {}
    for i, (W, b) in enumerate(params):
        save_dict[f"W{i}"] = W
        save_dict[f"b{i}"] = b
    np.savez(filepath, **save_dict)


def load_model(filepath, num_layers):
    data = np.load(filepath)
    params = []
    for i in range(num_layers):
        params.append((data[f"W{i}"], data[f"b{i}"]))
    return params


def init_layer(num_inputs, num_nodes):
    weights = np.random.randn(num_nodes, num_inputs) * np.sqrt(
        2.0 / num_inputs
    )  # weight for each node scaled based on number of inputs it gets
    biases = np.zeros(num_nodes)
    return weights, biases


def init_network(layer_sizes):
    params = []
    for i in range(len(layer_sizes) - 1):
        w, b = init_layer(layer_sizes[i], layer_sizes[i + 1])
        params.append((w, b))
    return params  # list of Weights(layers),biases for each layer


def backward(activations, weighted_sums, target, params):
    gradients = []
    delta = (activations[-1] - target) * (2 / target.shape[0])
    for i in reversed(range(len(params))):
        previous_activation = activations[i]
        weight, bias = params[i]
        weight_differential = np.outer(delta, previous_activation)
        bias_differential = delta
        gradients.insert(0, (weight_differential, bias_differential))

        if i > 0:
            delta = (delta @ weight) * relu_derivative(
                weighted_sums[i - 1]
            )  # i forgot why we were doing this tbh
    return gradients


def forward(input, params):
    layer_outputs = [input]  # output of each layer, starting with the raw input
    weighted_sums = []  # each layer's sum before activation is applied

    current_output = input
    for i, (weight, bias) in enumerate(params):
        weighted_sum = current_output @ weight.T + bias
        weighted_sums.append(weighted_sum)

        if i < len(params) - 1:
            current_output = relu(weighted_sum)
        else:
            current_output = (
                weighted_sum  # no activation on the final layer, regression task
            )

        layer_outputs.append(current_output)

    return layer_outputs, weighted_sums


def update(params, gradients, learning_rate):
    new_params = []
    for (weight, bias), (weight_differential, bias_differential) in zip(
        params, gradients
    ):
        weight = weight - learning_rate * weight_differential
        bias = bias - learning_rate * bias_differential
        new_params.append((weight, bias))
    return new_params


def train(params, input, target, learning_rate):
    activations, weighted_sums = forward(input, params)
    loss = mse_loss(activations[-1], target)
    gradients = backward(activations, weighted_sums, target, params)
    params = update(params, gradients, learning_rate)
    return params, loss


def training_loop(
    params, test_inputs, test_targets, num_samples=2000, list_length=5, log_every=10
):
    loss_history = []
    for epoch in range(EPOCHS):
        train_inputs, train_targets = generate_data(num_samples, list_length)

        total_loss = 0
        for input, target in zip(train_inputs, train_targets):
            params, loss = train(params, input, target, LEARNING_RATE)
            total_loss += loss
        train_loss = total_loss / len(train_inputs)
        loss_history.append(train_loss)

        if epoch % log_every == 0 or epoch == EPOCHS - 1:
            test_loss = evaluate(test_inputs, test_targets, params)
            print(
                f"epoch {epoch:4d}  train_loss={train_loss:.6f}  test_loss={test_loss:.6f}"
            )

    return params, loss_history


def main():
    test_inputs, test_targets = generate_data(500, 5)

    if MODEL_FILE.with_suffix(".npz").is_file():
        model = load_model(MODEL_FILE, len(LAYERS) - 1)
        print("loaded existing model")
    else:
        model = init_network(LAYERS)
        print("initialized new model")

    if TRAIN == True:
        model, loss_history = training_loop(model, test_inputs, test_targets)
        print("training finished")

    final_test_loss = evaluate(test_inputs, test_targets, model)
    print(f"\nfinal test loss: {final_test_loss:.6f}")

    save_model(model, MODEL_FILE)
    check_sorted_accuracy(test_inputs, test_targets, model)


def evaluate(inputs, targets, params):
    total_loss = 0
    for input, target in zip(inputs, targets):
        activations, _ = forward(input, params)
        prediction = activations[-1]
        total_loss += mse_loss(prediction, target)
    return total_loss / len(inputs)


def check_sorted_accuracy(inputs, targets, params, num_examples=5, tolerance=0.05):
    correct_order_count = 0
    correct_match_count = 0
    for input, target in zip(inputs, targets):
        activations, _ = forward(input, params)
        prediction = activations[-1]

        is_sorted = np.all(prediction[:-1] <= prediction[1:])
        if is_sorted:
            correct_order_count += 1

        is_close_to_target = np.all(np.abs(prediction - target) < tolerance)
        if is_close_to_target:
            correct_match_count += 1

    sorted_percent = 100 * correct_order_count / len(inputs)
    match_percent = 100 * correct_match_count / len(inputs)

    sample_lines = []
    for i in range(num_examples):
        input, target = inputs[i], targets[i]
        activations, _ = forward(input, params)
        prediction = activations[-1]
        sample_lines.append(
            f"  [{i}] input:      {np.round(input, 3)}\n"
            f"      prediction: {np.round(prediction, 3)}\n"
            f"      target:     {np.round(target, 3)}"
        )
    sample_block = "\n\n".join(sample_lines)

    model_size_kb = get_model_size(MODEL_FILE)

    log_string = f"""
{'=' * 20}
RUN SUMMARY
{'=' * 20}
  epochs         : {EPOCHS}
  model shape    : {LAYERS}
  learning rate  : {LEARNING_RATE}
  model size     : {model_size_kb:.2f} KB

  sorted outputs : {correct_order_count} / {len(inputs)}  ({sorted_percent:.1f}%)
  correct outputs: {correct_match_count} / {len(inputs)}  ({match_percent:.1f}%)

  sample predictions vs targets:
{sample_block}
{'=' * 20}
"""
    print(log_string)
    with open(LOG_FILE, "a") as f:
        f.write(log_string)


def get_model_size(filepath):
    file_path = filepath.with_suffix(".npz")
    size_bytes = file_path.stat().st_size
    size_kb = size_bytes / 1024
    return size_kb


main()
