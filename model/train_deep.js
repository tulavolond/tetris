// train.js
import * as tf from '@tensorflow/tfjs-node';
import { TetrisEnv } from './env.js';
import { NeuralAgent } from './agent.js';
import fs from 'fs';

const OBS_SIZE = 3 * 20 * 10;

function makeModel() {
  const model = tf.sequential();
  model.add(tf.layers.dense({ inputShape: [OBS_SIZE], units: 128, activation: 'relu' }));
  model.add(tf.layers.dense({ units: 128, activation: 'relu' }));
  model.add(tf.layers.dense({ units: 5, activation: 'softmax' }));
  model.compile({ optimizer: tf.train.adam(1e-3), loss: 'categoricalCrossentropy' });
  return model;
}

async function train(episodes = 500, gamma = 0.99) {
  const model = makeModel();
  const env = new TetrisEnv({ maxSteps: 500 });
  const agent = new NeuralAgent(tf, model);

  for (let ep = 0; ep < episodes; ep++) {
    let obs = env.reset();
    const states = [], actions = [], rewards = [];
    let done = false;

    while (!done) {
      const a = await agent.sample(obs, 1.0);
      const { obs: nobs, reward, done: d, info } = env.step(a);
      states.push(obs); actions.push(a); rewards.push(reward);
      obs = nobs; done = d;

      // обновим info до выхода
      if (d) ep_info = info;
    }

    // дисконтированные return
    const returns = new Array(rewards.length);
    let G = 0;
    for (let i = rewards.length - 1; i >= 0; i--) { G = rewards[i] + gamma * G; returns[i] = G; }
    const mean = returns.reduce((a, b) => a + b, 0) / returns.length;
    const std = Math.sqrt(returns.reduce((a, b) => a + (b - mean) ** 2, 0) / returns.length) + 1e-8;
    const adv = returns.map(r => (r - mean) / std);

    const x = tf.tensor2d(states, [states.length, OBS_SIZE]);
    const y = tf.oneHot(tf.tensor1d(actions, 'int32'), 5);
    const weights = tf.tensor1d(adv.map(v => Math.max(v, 0.01)));
    await model.fit(x, y, { sampleWeight: weights, epochs: 1, verbose: 0 });
    x.dispose(); y.dispose(); weights.dispose();

    if (ep % 10 === 0) {
      console.log(`ep=${ep} lines=${info.lines} pieces=${info.pieces} steps=${rewards.length}`);
    }
  }

  // ⚠️ Сохраняем в "браузерном" формате
  await model.save('file://./model_web');
  // получится: model_web/model.json + model_web/group1-shard1of1.bin
  console.log('Model saved to ./model_web/');
}

train().catch(console.error);