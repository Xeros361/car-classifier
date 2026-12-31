# Car Classifier - Neural Network from Scratch

This small neural network classifies cars as sports cars or non-sports cars. The forward pass and backpropagation are written in Python from scratch. The project uses `pandas` to load and prepare the data.

## What the Model Does

The model uses four features:

- Top speed (km/h)
- Weight (kg)
- Acceleration time from 0 to 100 km/h (seconds)
- Number of seats

The network returns a score between 0 and 1. A score of 0.5 or higher means the model predicts a sports car.

---

## Project Structure

- `main.py` runs training, reports accuracy and starts the interactive classifier.
- `train.py` calculates gradients and updates the weights and biases.
- `model.py` defines the forward pass, ReLU and sigmoid.
- `data.py` loads the CSV files and normalizes the features.
- `metrics.py` calculates mean squared error and accuracy.
- `user_input.py` reads car specifications from the terminal and predicts the class.

---

## How It Works

### Architecture

- Input layer: 4 neurons (one for each feature)
- Hidden layer 1: 4 neurons, with ReLU activation
- Hidden layer 2: 4 neurons, with ReLU activation
- Output layer: 1 neuron with sigmoid activation

### Training

- Loss function: Mean Squared Error (MSE)
- Optimization: full-batch gradient descent with backpropagation
- Learning rate: 0.5
- Epochs: 250

You can change `learning_rate` and `epochs` in `main.py`. The program converts the normalized features to Python lists once before training. After the last update, it uses the final weights to calculate training and test accuracy.

---

## Dataset

Both CSV files contain synthetic data.

- `cars.csv` contains 200 training examples (100 sports cars and 100 non-sports cars).
- `test_cars.csv` contains 50 test examples (25 sports cars and 25 non-sports cars).

### Normalization

The program calculates the minimum and maximum of each feature using only the training data. It uses those same values to scale the training data, test data and cars entered in the terminal.

## How to Run (Windows)

1. Install Python 3 and download or clone the repository.
2. Open a terminal in the project folder.
3. Install pandas with `python -m pip install pandas`.
4. Run `python main.py`.
5. After training, type `y` to classify a car or `n` to exit.

## Example Results

In one run with the default settings, the model correctly classified all 200 training examples and all 50 test examples. These results apply to the included synthetic datasets.
