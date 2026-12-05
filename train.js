// train.js
import * as tf from '@tensorflow/tfjs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { TetrisEnv } from './env.js';

const NUM_FEATURES = 4;

function makeModel() {
  const model = tf.sequential();
  model.add(tf.layers.dense({ inputShape: [NUM_FEATURES], units: 32, activation: 'relu' }));
  model.add(tf.layers.dense({ units: 32, activation: 'relu' }));
  model.add(tf.layers.dense({ units: 1, activation: 'linear' }));
  model.compile({ optimizer: tf.train.adam(1e-3), loss: 'meanSquaredError' });
  return model;
}

async function saveModelToDisk(model, dirPath) {
  await fs.mkdir(dirPath, { recursive: true });
  await model.save(tf.io.withSaveHandler(async (artifacts) => {
    const modelJSON = {
      modelTopology: artifacts.modelTopology,
      weightsManifest: [{ paths: ['weights.bin'], weights: artifacts.weightSpecs }]
    };
    await fs.writeFile(path.join(dirPath, 'model.json'), JSON.stringify(modelJSON));
    await fs.writeFile(path.join(dirPath, 'weights.bin'), Buffer.from(artifacts.weightData));
    return { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: 'JSON' } };
  }));
}

async function train(episodes = 1200, gamma = 0.95) {
  const model = makeModel();
  const env = new TetrisEnv({ maxPieces: 500 });
  const memory = [];
  const MAX_MEM = 10000;
  const BATCH_SIZE = 256;

  for (let ep = 0; ep < episodes; ep++) {
    let nextStates = env.reset();
    let epsilon = Math.max(0.02, 1.0 - ep / (episodes * 0.7));
    let done = false;
    let lastInfo = { lines: 0, pieces: 0 };


    while (!done && nextStates.length > 0) {
      let chosen;
      if (Math.random() < epsilon) {
        chosen = nextStates[(Math.random() * nextStates.length) | 0];
      } else {
        const scores = tf.tidy(() => {
          const feats = tf.tensor2d(nextStates.map(s => s.features), [nextStates.length, NUM_FEATURES]);
          return model.predict(feats).dataSync();
        });
        let bestIdx = 0;
        for (let i = 1; i < scores.length; i++) {
          if (scores[i] > scores[bestIdx]) bestIdx = i;
        }
        chosen = nextStates[bestIdx];
      }

      const res = env.step(chosen);
      memory.push({
        features: chosen.features,
        reward: res.reward,
        nextFeatures: res.nextStates ? res.nextStates.map(s => s.features) : [],
        done: res.done
      });
      // if (memory.length > MAX_MEM) memory.shift();
      if (memory.length > MAX_MEM) memory.splice(0, memory.length - MAX_MEM);

      nextStates = res.nextStates;
      done = res.done;
      lastInfo = res.info;
    }

    if (memory.length >= BATCH_SIZE) {
      const batch = Array.from({ length: BATCH_SIZE }, () => memory[(Math.random() * memory.length) | 0]);
      const targets = [];

      for (const item of batch) {
        if (item.done || item.nextFeatures.length === 0) {
          targets.push(item.reward);
        } else {
          const maxNext = tf.tidy(() => {
            const t = tf.tensor2d(item.nextFeatures, [item.nextFeatures.length, NUM_FEATURES]);
            return model.predict(t).max().dataSync()[0];
          });
          targets.push(item.reward + gamma * maxNext);
        }
      }

      const xs = tf.tensor2d(batch.map(b => b.features), [BATCH_SIZE, NUM_FEATURES]);
      const ys = tf.tensor2d(targets, [BATCH_SIZE, 1]);
      // await model.fit(xs, ys, { epochs: 1, batchSize: 64, verbose: 0 });
      await model.fit(xs, ys, { epochs: 1, batchSize: BATCH_SIZE, verbose: 0 });
      xs.dispose();
      ys.dispose();
    }

    if (ep % 20 === 0) {
      console.log(`ep=${ep} eps=${epsilon.toFixed(2)} lines=${lastInfo.lines} pieces=${lastInfo.pieces}`);
    }

    if (!done && nextStates.length == 0) {
      console.log(`ep=${ep} eps=${epsilon.toFixed(2)} lines=${lastInfo.lines} pieces=${lastInfo.pieces}`);
    }

    if (lastInfo.pieces == 500) break; 

  }

  await saveModelToDisk(model, './model');
  console.log('Обучение завершено, модель сохранена в ./model');
}

train().catch(console.error);


































// // train.js
// import * as tf from '@tensorflow/tfjs';
// import fs from 'node:fs/promises';
// import path from 'node:path';
// import { TetrisEnv } from './env.js';

// const NUM_FEATURES = 4;

// function makeModel() {
//   const model = tf.sequential();
//   model.add(tf.layers.dense({ inputShape: [NUM_FEATURES], units: 32, activation: 'relu' }));
//   model.add(tf.layers.dense({ units: 32, activation: 'relu' }));
//   model.add(tf.layers.dense({ units: 1, activation: 'linear' }));
//   model.compile({ optimizer: tf.train.adam(1e-3), loss: 'meanSquaredError' });
//   return model;
// }

// async function saveModelToDisk(model, dirPath) {
//   await fs.mkdir(dirPath, { recursive: true });
//   await model.save(tf.io.withSaveHandler(async (artifacts) => {
//     const modelJSON = {
//       modelTopology: artifacts.modelTopology,
//       weightsManifest: [{ paths: ['weights.bin'], weights: artifacts.weightSpecs }]
//     };
//     await fs.writeFile(path.join(dirPath, 'model.json'), JSON.stringify(modelJSON));
//     await fs.writeFile(path.join(dirPath, 'weights.bin'), Buffer.from(artifacts.weightData));
//     return { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: 'JSON' } };
//   }));
// }

// async function train(episodes = 1000, gamma = 0.95) {
//   const model = makeModel();
//   const env = new TetrisEnv({ maxPieces: 300 });
//   const memory = [];
//   const MAX_MEM = 10000;
//   const BATCH_SIZE = 256;

//   for (let ep = 0; ep < episodes; ep++) {
//     let nextStates = env.reset();
//     let epsilon = Math.max(0.02, 1.0 - ep / (episodes * 0.7));
//     let done = false;
//     let lastInfo = { lines: 0, pieces: 0 };

//     while (!done && nextStates.length > 0) {
//       let chosen;
//       if (Math.random() < epsilon) {
//         chosen = nextStates[(Math.random() * nextStates.length) | 0];
//       } else {
//         const scores = tf.tidy(() => {
//           const feats = tf.tensor2d(nextStates.map(s => s.features), [nextStates.length, NUM_FEATURES]);
//           return model.predict(feats).dataSync();
//         });
//         let bestIdx = 0;
//         for (let i = 1; i < scores.length; i++) {
//           if (scores[i] > scores[bestIdx]) bestIdx = i;
//         }
//         chosen = nextStates[bestIdx];
//       }

//       const res = env.step(chosen);
//       memory.push({
//         features: chosen.features,
//         reward: res.reward,
//         nextFeatures: res.nextStates ? res.nextStates.map(s => s.features) : [],
//         done: res.done
//       });
//       if (memory.length > MAX_MEM) memory.shift();

//       nextStates = res.nextStates;
//       done = res.done;
//       lastInfo = res.info;
//     }

//     if (memory.length >= BATCH_SIZE) {
//       const batch = Array.from({ length: BATCH_SIZE }, () => memory[(Math.random() * memory.length) | 0]);
//       const targets = [];

//       for (const item of batch) {
//         if (item.done || item.nextFeatures.length === 0) {
//           targets.push(item.reward);
//         } else {
//           const maxNext = tf.tidy(() => {
//             const t = tf.tensor2d(item.nextFeatures, [item.nextFeatures.length, NUM_FEATURES]);
//             return model.predict(t).max().dataSync()[0];
//           });
//           targets.push(item.reward + gamma * maxNext);
//         }
//       }

//       const xs = tf.tensor2d(batch.map(b => b.features), [BATCH_SIZE, NUM_FEATURES]);
//       const ys = tf.tensor2d(targets, [BATCH_SIZE, 1]);
//       await model.fit(xs, ys, { epochs: 1, batchSize: 64, verbose: 0 });
//       xs.dispose();
//       ys.dispose();
//     }

//     if (ep % 20 === 0) {
//       console.log(`ep=${ep} eps=${epsilon.toFixed(2)} lines=${lastInfo.lines} pieces=${lastInfo.pieces}`);
//     }
//   }

//   await saveModelToDisk(model, './model');
//   console.log('Обучение завершено, модель сохранена в ./model');
// }

// train().catch(console.error);





























// // train.js
// import * as tf from '@tensorflow/tfjs';
// import fs from 'node:fs/promises';
// import path from 'node:path';
// import { TetrisEnv } from './env.js';

// const OBS_SIZE = 3 * 20 * 10;

// function makeModel() {
//   const model = tf.sequential();
//   model.add(tf.layers.dense({ inputShape: [OBS_SIZE], units: 128, activation: 'relu' }));
//   model.add(tf.layers.dense({ units: 128, activation: 'relu' }));
//   model.add(tf.layers.dense({ units: 5, activation: 'softmax' }));
//   model.compile({ optimizer: tf.train.adam(3e-4), loss: 'categoricalCrossentropy' });
//   return model;
// }

// function sampleFromProbs(p) {
//   const r = Math.random();
//   let acc = 0;
//   for (let i = 0; i < p.length; i++) { acc += p[i]; if (r < acc) return i; }
//   return p.length - 1;
// }

// async function saveModelToDisk(model, dirPath) {
//   await fs.mkdir(dirPath, { recursive: true });
//   await model.save(tf.io.withSaveHandler(async (artifacts) => {
//     const modelJSON = {
//       modelTopology: artifacts.modelTopology,
//       weightsManifest: [{
//         paths: ['weights.bin'],
//         weights: artifacts.weightSpecs
//       }]
//     };
//     await fs.writeFile(path.join(dirPath, 'model.json'), JSON.stringify(modelJSON));
//     await fs.writeFile(path.join(dirPath, 'weights.bin'), Buffer.from(artifacts.weightData));
//     return { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: 'JSON' } };
//   }));
// }

// async function train(episodes = 3000, gamma = 0.99) {
//   const model = makeModel();
//   const env = new TetrisEnv({ maxSteps: 500 });

//   for (let ep = 0; ep < episodes; ep++) {
//     let obs = env.reset();
//     const states = [], actions = [], rewards = [];
//     let done = false;
//     let lastInfo = { lines: 0, pieces: 0 };

//     while (!done) {
//       const probs = tf.tidy(() => {
//         const t = tf.tensor2d(obs, [1, OBS_SIZE]);
//         return model.predict(t).dataSync();
//       });
//       const a = sampleFromProbs(probs);
//       const { obs: nobs, reward, done: d, info } = env.step(a);
//       states.push(obs); actions.push(a); rewards.push(reward);
//       obs = nobs; done = d; lastInfo = info;
//     }

//     const returns = new Array(rewards.length);
//     let G = 0;
//     for (let i = rewards.length - 1; i >= 0; i--) { G = rewards[i] + gamma * G; returns[i] = G; }
//     const mean = returns.reduce((a, b) => a + b, 0) / returns.length;
//     const std = Math.sqrt(returns.reduce((a, b) => a + (b - mean) ** 2, 0) / returns.length) + 1e-8;
//     const adv = returns.map(r => (r - mean) / std);

//     const { x, weightedY } = tf.tidy(() => {
//       const xTensor = tf.tensor2d(states, [states.length, OBS_SIZE]);
//       const yOneHot = tf.oneHot(tf.tensor1d(actions, 'int32'), 5);
//       const wCol = tf.tensor2d(adv.map(v => Math.max(v, 0)), [states.length, 1]);
//       return { x: xTensor, weightedY: yOneHot.mul(wCol) };
//     });

//     await model.fit(x, weightedY, { epochs: 1, verbose: 0 });
//     x.dispose();
//     weightedY.dispose();

//     if (ep % 50 === 0)
//       console.log(`ep=${ep} lines=${lastInfo.lines} pieces=${lastInfo.pieces} steps=${rewards.length}`);
//   }

//   await saveModelToDisk(model, './model');
//   console.log('Обучение завершено, модель сохранена в ./model');
// }

// train().catch(console.error);















// // train.js
// import * as tf from '@tensorflow/tfjs';
// import fs from 'node:fs/promises';
// import path from 'node:path';
// import { TetrisEnv } from './env.js';

// const OBS_SIZE = 3 * 20 * 10;

// function makeModel() {
//   const model = tf.sequential();
//   model.add(tf.layers.dense({ inputShape: [OBS_SIZE], units: 128, activation: 'relu' }));
//   model.add(tf.layers.dense({ units: 128, activation: 'relu' }));
//   model.add(tf.layers.dense({ units: 5, activation: 'softmax' })); // policy
//   model.compile({ optimizer: tf.train.adam(3e-4), loss: 'categoricalCrossentropy' });
//   return model;
// }

// function sampleFromProbs(p) {
//   const r = Math.random();
//   let acc = 0;
//   for (let i = 0; i < p.length; i++) { acc += p[i]; if (r < acc) return i; }
//   return p.length - 1;
// }

// async function saveModelToDisk(model, dirPath) {
//   await fs.mkdir(dirPath, { recursive: true });
//   await model.save(tf.io.withSaveHandler(async (artifacts) => {
//     const modelJSON = {
//       modelTopology: artifacts.modelTopology,
//       weightsManifest: [{
//         paths: ['weights.bin'],
//         weights: artifacts.weightSpecs
//       }]
//     };
//     await fs.writeFile(path.join(dirPath, 'model.json'), JSON.stringify(modelJSON));
//     await fs.writeFile(path.join(dirPath, 'weights.bin'), Buffer.from(artifacts.weightData));
//     return { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: 'JSON' } };
//   }));
// }

// async function train(episodes = 500, gamma = 0.99) {
//   const model = makeModel();
//   const env = new TetrisEnv({ maxSteps: 3000 });

//   for (let ep = 0; ep < episodes; ep++) {
//     let obs = env.reset();
//     const states = [], actions = [], rewards = [];
//     let done = false;
//     let lastInfo = { lines: 0, pieces: 0 };

//     while (!done) {
//       const probs = tf.tidy(() => {
//         const t = tf.tensor2d(obs, [1, OBS_SIZE]);
//         return model.predict(t).dataSync();
//       });
//       const a = sampleFromProbs(probs);
//       const { obs: nobs, reward, done: d, info } = env.step(a);
//       states.push(obs); actions.push(a); rewards.push(reward);
//       obs = nobs; done = d; lastInfo = info;
//     }

//     const returns = new Array(rewards.length);
//     let G = 0;
//     for (let i = rewards.length - 1; i >= 0; i--) { G = rewards[i] + gamma * G; returns[i] = G; }
//     const mean = returns.reduce((a, b) => a + b, 0) / returns.length;
//     const std = Math.sqrt(returns.reduce((a, b) => a + (b - mean) ** 2, 0) / returns.length) + 1e-8;
//     const adv = returns.map(r => (r - mean) / std);

//     // Эквивалент sampleWeight для categoricalCrossentropy: умножаем oneHot-метки на веса
//     const { x, weightedY } = tf.tidy(() => {
//       const xTensor = tf.tensor2d(states, [states.length, OBS_SIZE]);
//       const yOneHot = tf.oneHot(tf.tensor1d(actions, 'int32'), 5);
//       const wCol = tf.tensor2d(adv.map(v => Math.max(v, 0)), [states.length, 1]);
//       return { x: xTensor, weightedY: yOneHot.mul(wCol) };
//     });

//     await model.fit(x, weightedY, { epochs: 1, verbose: 0 });
//     x.dispose();
//     weightedY.dispose();

//     if (ep % 10 === 0)
//       console.log(`ep=${ep} lines=${lastInfo.lines} pieces=${lastInfo.pieces} steps=${rewards.length}`);
//   }

//   await saveModelToDisk(model, './model');
//   console.log('Обучение завершено, модель сохранена в ./model');
// }

// train().catch(console.error);









// // train.js
// import * as tf from '@tensorflow/tfjs-node';
// import { TetrisEnv } from './env.js';

// const OBS_SIZE = 3 * 20 * 10;

// function makeModel() {
//   const model = tf.sequential();
//   model.add(tf.layers.dense({ inputShape: [OBS_SIZE], units: 128, activation: 'relu' }));
//   model.add(tf.layers.dense({ units: 128, activation: 'relu' }));
//   model.add(tf.layers.dense({ units: 5, activation: 'softmax' })); // policy
//   model.compile({ optimizer: tf.train.adam(1e-3), loss: 'categoricalCrossentropy' });
//   return model;
// }

// function sampleFromProbs(p) {
//   const r = Math.random();
//   let acc = 0;
//   for (let i = 0; i < p.length; i++) { acc += p[i]; if (r < acc) return i; }
//   return p.length - 1;
// }

// async function train(episodes = 500, gamma = 0.99) {
//   const model = makeModel();
//   const env = new TetrisEnv({ maxSteps: 500 });

//   for (let ep = 0; ep < episodes; ep++) {
//     let obs = env.reset();
//     const states = [], actions = [], rewards = [];
//     let done = false;
//     while (!done) {
//       const probs = tf.tidy(() => {
//         const t = tf.tensor2d(obs, [1, OBS_SIZE]);
//         return model.predict(t).dataSync();
//       });
//       const a = sampleFromProbs(probs);
//       const { obs: nobs, reward, done: d, info } = env.step(a);
//       states.push(obs); actions.push(a); rewards.push(reward);
//       obs = nobs; done = d;
//     }
//     // returns с дисконтом
//     const returns = new Array(rewards.length);
//     let G = 0;
//     for (let i = rewards.length - 1; i >= 0; i--) { G = rewards[i] + gamma * G; returns[i] = G; }
//     const mean = returns.reduce((a, b) => a + b, 0) / returns.length;
//     const std = Math.sqrt(returns.reduce((a, b) => a + (b - mean) ** 2, 0) / returns.length) + 1e-8;
//     const adv = returns.map(r => (r - mean) / std);

//     // один батч-апдейт
//     const x = tf.tensor2d(states, [states.length, OBS_SIZE]);
//     const y = tf.oneHot(tf.tensor1d(actions, 'int32'), 5);
//     const weights = tf.tensor1d(adv.map(v => Math.max(v, 0))); // фильтр плохих
//     await model.fit(x, y, { sampleWeight: weights, epochs: 1, verbose: 0 });
//     x.dispose(); y.dispose(); weights.dispose();

//     if (ep % 10 === 0)
//       console.log(`ep=${ep} lines=${info.lines} pieces=${info.pieces} steps=${rewards.length}`);
//   }
//   await model.save('file://./model');
// }

// train().catch(console.error);