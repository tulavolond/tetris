// agent.js
// Общий интерфейс: агент получает obs (Float32Array) → возвращает действие (0..4)

export class RandomAgent {
  constructor(actionSpace = 5) { this.actionSpace = actionSpace; }
  async act(obs) { return (Math.random() * this.actionSpace) | 0; }
}

// Для браузера и Node: обёртка над tf.Model
export class NeuralAgent {
  constructor(tf, model) {
    this.tf = tf;
    this.model = model;
    this.OBS_SIZE = 3 * 20 * 10;
  }

  async act(obs) {
    return this.tf.tidy(() => {
      const input = this.tf.tensor2d(obs, [1, this.OBS_SIZE]);
      const probs = this.model.predict(input);
      return probs.argMax(-1).dataSync()[0];
    });
  }

  // Сэмплирование по вероятностям (для обучения / исследования)
  async sample(obs, temperature = 1.0) {
    return this.tf.tidy(() => {
      const input = this.tf.tensor2d(obs, [1, this.OBS_SIZE]);
      const probs = this.model.predict(input).dataSync();
      // temperature-сэмплирование
      const scaled = Array.from(probs).map(p => Math.pow(p, 1 / temperature));
      const sum = scaled.reduce((a, b) => a + b, 0);
      const r = Math.random() * sum;
      let acc = 0;
      for (let i = 0; i < scaled.length; i++) {
        acc += scaled[i];
        if (r < acc) return i;
      }
      return scaled.length - 1;
    });
  }
}