import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import pickle
import os
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import random

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.1):
        self.learning_rate = learning_rate

        # Ініціалізація ваг з випадковими значеннями
        self.W1 = np.random.randn(hidden_size, input_size) * 0.01
        self.b1 = np.zeros((hidden_size, 1))
        self.W2 = np.random.randn(output_size, hidden_size) * 0.01
        self.b2 = np.zeros((output_size, 1))

    def relu(self, x):
        return np.maximum(0, x)

    def relu_derivative(self, x):
        return (x > 0).astype(float)

    def softmax(self, x):
        exp_x = np.exp(x - np.max(x))  # Для числової стабільності
        return exp_x / np.sum(exp_x, axis=0, keepdims=True)

    def forward(self, X):
        # Пряме поширення
        self.Z1 = np.dot(self.W1, X) + self.b1
        self.A1 = self.relu(self.Z1)
        self.Z2 = np.dot(self.W2, self.A1) + self.b2
        self.A2 = self.softmax(self.Z2)
        return self.A2

    def compute_loss(self, Y, Y_hat):
        # Перехресна ентропія
        m = Y.shape[1]
        loss = -np.sum(Y * np.log(Y_hat + 1e-8)) / m
        return loss

    def backward(self, X, Y, Y_hat):
        m = X.shape[1]

        # Зворотне поширення
        dZ2 = Y_hat - Y
        dW2 = np.dot(dZ2, self.A1.T) / m
        db2 = np.sum(dZ2, axis=1, keepdims=True) / m

        dA1 = np.dot(self.W2.T, dZ2)
        dZ1 = dA1 * self.relu_derivative(self.Z1)
        dW1 = np.dot(dZ1, X.T) / m
        db1 = np.sum(dZ1, axis=1, keepdims=True) / m

        # Оновлення ваг
        self.W2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2
        self.W1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1

    def train(self, X, Y, epochs=1000, batch_size=32):
        losses = []
        m = X.shape[1]

        for epoch in range(epochs):
            # Міні-батч навчання
            for i in range(0, m, batch_size):
                end = min(i + batch_size, m)
                X_batch = X[:, i:end]
                Y_batch = Y[:, i:end]

                # Пряме та зворотне поширення
                Y_hat = self.forward(X_batch)
                self.backward(X_batch, Y_batch, Y_hat)

            # Обчислення втрат кожні 5 епох
            if epoch % 5 == 0:
                Y_hat_full = self.forward(X)
                loss = self.compute_loss(Y, Y_hat_full)
                losses.append(loss)
                accuracy = self.accuracy(X, Y)
                print(f"Епоха {epoch}, Втрати: {loss:.4f}, Точність: {accuracy:.4f}")

        return losses

    def predict(self, X):
        Y_hat = self.forward(X)
        return np.argmax(Y_hat, axis=0)

    def accuracy(self, X, Y):
        predictions = self.predict(X)
        true_labels = np.argmax(Y, axis=0)
        return np.mean(predictions == true_labels)


class LetterRecognizer:
    def __init__(self):
        self.model = None
        self.is_trained = False

        self.mapping = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def load_emnist_mat(self):
        filename = "emnist-letters.mat"

        mat = sio.loadmat(filename)

        train_data = mat['dataset'][0, 0]['train'][0, 0]
        test_data = mat['dataset'][0, 0]['test'][0, 0]

        def process(data):
            images = data['images'].astype('float32') / 255.0
            labels = data['labels'].astype(int).flatten()

            images = images.reshape(-1, 28, 28)
            images = np.array([img.T for img in images])
            X = images.reshape(-1, 784).T

            Y = self.one_hot_encode(labels, num_classes=26).T
            return X, Y

        (X_train, Y_train), (X_test, Y_test) = process(train_data), process(test_data)

        return (X_train, Y_train), (X_test, Y_test)

    def one_hot_encode(self, y, num_classes=26):
        return np.eye(num_classes)[y - 1]

    def create_and_train_model(self, hidden_units=256, epochs=500, learning_rate=0.05):
        (X_train, Y_train), (X_test, Y_test) = self.load_emnist_mat()

        input_size = X_train.shape[0]
        output_size = 26

        self.model = NeuralNetwork(
            input_size=input_size,
            hidden_size=hidden_units,
            output_size=output_size,
            learning_rate=learning_rate
        )

        losses = self.model.train(X_train, Y_train, epochs=epochs)
        self.is_trained = True

        return losses

    def predict_letter(self, image_path):
        if not self.is_trained:
            print("Model isn't trained! First you should call create_and_train_model().")
            return None

        try:
            # Завантаження та обробка зображення
            img = Image.open(image_path).convert('L')
            img = img.resize((28, 28))
            img_array = np.array(img) / 255.0

            # Вирівнюємо та підготовлюємо дані
            img_flat = img_array.reshape(784, 1)

            prediction_probs = self.model.forward(img_flat)
            class_idx = np.argmax(prediction_probs)
            confidence = np.max(prediction_probs)

            letter = self.mapping[class_idx]

            plt.figure(figsize=(12, 4))

            plt.subplot(1, 2, 1)
            plt.imshow(img_array, cmap='gray')
            plt.title(f"Input image")
            plt.axis('off')

            plt.subplot(1, 2, 2)
            bars = plt.bar(range(26), prediction_probs.flatten())
            bars[class_idx].set_color('red')

            plt.title(f"Result: {letter}\nConfidence: {confidence:.2f}")
            plt.xlabel('Letters')
            plt.ylabel('Probability')
            plt.xticks(range(26), list(self.mapping))

            plt.tight_layout()
            plt.show()

            print(f"Recognized letter: {letter} (confidence: {confidence:.2%})")

            return letter, confidence
        except Exception as e:
            print(f"Image processing error: {e}")
            return None

    def save_model(self, filename='letter_recognizer_model.pkl'):
        if self.is_trained:
            with open(filename, 'wb') as f:
                pickle.dump(self.model, f)
            print(f"Model saved as {filename}")

    def load_model(self, filename='letter_recognizer_model.pkl'):
        with open(filename, 'rb') as f:
            self.model = pickle.load(f)
        self.is_trained = True
        print(f"Model loaded from {filename}")


def create_test_image(letter, filename='test_letter.png'):
    size = 100
    img = Image.new('L', (size, size), color=0)
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("arialbd.ttf", 80)
    except:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), str(letter), font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]

    draw.text(((size - w) / 2 - bbox[0], (size - h) / 2 - bbox[1]),
              str(letter), fill=255, font=font)

    img = img.rotate(random.uniform(-10, 10), resample=Image.BICUBIC)
    img = img.resize((28, 28), resample=Image.LANCZOS)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))

    img.save(filename)
    print(f"Test image created: {filename}")
    return filename


def main():
    recognizer = LetterRecognizer()

    print("MODEL LEARNING")

    # if os.path.exists("letter_recognizer_model.pkl"):
    #     recognizer.load_model()

    accuracy = recognizer.create_and_train_model(
        hidden_units=256,
        epochs=21,
        learning_rate=0.01
    )

    recognizer.save_model()

    print("TESTING ON OUR OWN IMAGES")
    test_letter = 'I'
    test_image_path = create_test_image(test_letter)

    result = recognizer.predict_letter("G_28x28.png")

    if result:
        letter, confidence = result
        print(f"Letter {letter} is recognized with {confidence:.2%}")

    result = recognizer.predict_letter("Q_28x28.png")

    if result:
        letter, confidence = result
        print(f"Letter {letter} is recognized with {confidence:.2%}")


if __name__ == '__main__':
    main()