// train.js
// DQN для тетриса. Изменения против прошлой версии:
//   - отдельная target-сеть (цели Беллмана не двигаются вместе с обучаемой сетью);
//   - градиентный шаг каждые TRAIN_EVERY env-шагов, а не раз в эпизод;
//   - нормализация признаков бегущей статистикой (Welford);
//   - huber loss вместо MSE (устойчив к выбросам награды);
//   - кольцевой replay-буфер без shift();
//   - жадный eval-раз в EVAL_EVERY эпизодов + чекпойнт лучшей модели;
//   - опциональный node-бэкенд (tfjs-node), если пакет установлен.
import * as tf from '@tensorflow/tfjs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { TetrisEnv } from './env.js';

try { require('@tensorflow/tfjs-node'); } catch { /* нет пакета — считаем на CPU */ }

const NUM_FEATURES = 4;
const LR = 1e-3;                 // Adam, с нормализованными признаками достаточно
const GAMMA = 0.95;              // дисконт
const MAX_MEM = 50000;           // буфер в 5 раз больше — выборки декоррелированы
const BATCH_SIZE = 64;           // один fit = один шаг оптимизатора на 64 сэмпла
const TRAIN_EVERY = 4;           // шаг градиента на каждые 4 перехода в среде
const TARGET_UPDATE_EVERY = 2000;// steps, не эпизоды: копия весов online -> target
const EVAL_EVERY = 50;           // эпизоды

function makeModel() {
  const model = tf.sequential();
  model.add(tf.layers.dense({ inputShape: [NUM_FEATURES], units: 32, activation: 'relu' }));
  model.add(tf.layers.dense({ units: 32, activation: 'relu' }));
  model.add(tf.layers.dense({ units: 1, activation: 'linear' }));
  // huber: выброс (редкая награда за много линий) не разносит градиент всего батча
  model.compile({ optimizer: tf.train.adam(LR), loss: tf.losses.huberLoss });
  return model;
}

// ---------- нормализация признаков (бегущие mean/std, Welford) ----------
const stats = { count: 0, mean: new Float32Array(NUM_FEATURES), m2: new Float32Array(NUM_FEATURES) };

function updateStats(f) {
  // f — Float32Array длины NUM_FEATURES; обновляет count/mean/m2 по каждому признаку
  stats.count++;
  for (let i = 0; i < NUM_FEATURES; i++) {
    const delta = f[i] - stats.mean[i];
    stats.mean[i] += delta / stats.count;
    stats.m2[i] += delta * (f[i] - stats.mean[i]); // delta2 после обновления mean
  }
}

function std(i) { return Math.max(Math.sqrt(stats.m2[i] / Math.max(stats.count, 1)), 1e-6); }

function featsTensor(list) {
  // list: number[][] сырых признаков -> тензор [n, NUM_FEATURES], нормализованный текущими stats.
  // Нормализуем в момент построения тензора, а не при сохранении в буфер: старые переходы
  // пересчитываются по актуальным среднему/отклонению, дрейф не накапливается.
  const flat = new Float32Array(list.length * NUM_FEATURES);
  for (let i = 0; i < list.length; i++) {
    for (let j = 0; j < NUM_FEATURES; j++) flat[i * NUM_FEATURES + j] = (list[i][j] - stats.mean[j]) / std(j);
  }
  return tf.tensor2d(flat, [list.length, NUM_FEATURES]);
}

// ---------- кольцевой replay-буфер: без shift(), O(1) на запись и выборку ----------
const replay = { data: new Array(MAX_MEM), count: 0, pos: 0 };

function remember(t) {
  replay.data[replay.pos] = t;                       // перезапись самого старого при переполнении
  replay.pos = (replay.pos + 1) % MAX_MEM;
  replay.count = Math.min(replay.count + 1, MAX_MEM);
}

function sampleBatch() {
  return Array.from({ length: BATCH_SIZE }, () => replay.data[(Math.random() * replay.count) | 0]);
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

async function train(episodes = 1000, gamma = GAMMA) {
  const model = makeModel();
  const targetModel = makeModel();
  // стартовые веса одинаковые: в первые шаги цели = r, не случайный шум
  targetModel.setWeights(model.getWeights().map((t) => t.clone()));

  const env = new TetrisEnv({ maxPieces: 300 });
  let globalStep = 0, lastLoss = NaN, bestEvalLines = -1;

  async function trainStep() {
    const batch = sampleBatch();
    const targets = new Float32Array(BATCH_SIZE);
    for (let k = 0; k < BATCH_SIZE; k++) {
      const item = batch[k];
      if (item.done || item.nextFeatures.length === 0) {
        targets[k] = item.reward; // терминальный переход: цель — только немедленная награда
        continue;
      }
      // Double DQN: действие выбирает online-сеть, значение даёт target-сеть —
      // убирает систематическое завышение max Q(s') у одной и той же модели.
      targets[k] = tf.tidy(() => {
        const t = featsTensor(item.nextFeatures);          // [n, 4], нормализовано
        const idx = model.predict(t).argMax(1).dataSync()[0];  // какой ход лучший
        return targetModel.predict(t).gather(idx).dataSync()[0]; // насколько он ценен
      });
      targets[k] = item.reward + gamma * targets[k];
    }
    const xs = featsTensor(batch.map((b) => b.features));
    const ys = tf.tensor2d(targets, [BATCH_SIZE, 1]);
    const h = await model.fit(xs, ys, { epochs: 1, batchSize: BATCH_SIZE, verbose: 0 });
    lastLoss = h.history.loss[0];
    xs.dispose();
    ys.dispose();
  }

  function updateTarget() {
    // жёсткая копия: выбираем редкие «снимки» весов, а не мягкое обновление каждый шаг —
    // меньше тензорного мусора, цели стабильны между копиями.
    const src = model.getWeights();
    targetModel.setWeights(src.map((t) => t.clone()));
    tf.dispose(src);
  }

  async function runEpisode(explore, intoReplay) {
    // Общий прогон эпизода: explore=true — ε-жадный с записью в буфер и обучением,
    // explore=false — чисто жадный eval (без шума, без записи, без градиентов).
    let states = env.reset();
    let epsilon = explore ? Math.max(0.02, 1.0 - ep / (episodes * 0.98)) : 0;
    let done = false, info = { lines: 0, pieces: 0 };
    while (!done && states.length > 0) {
      let chosen;
      if (Math.random() < epsilon) {
        chosen = states[(Math.random() * states.length) | 0];
      } else {
        const scores = tf.tidy(() => model.predict(featsTensor(states.map((s) => s.features))).dataSync());
        let best = 0;
        for (let i = 1; i < scores.length; i++) if (scores[i] > scores[best]) best = i;
        chosen = states[best];
      }
      const res = env.step(chosen);
      if (intoReplay) {
        updateStats(new Float32Array(chosen.features)); // статистика только по реальной политике
        remember({
          features: chosen.features,
          reward: res.reward,
          nextFeatures: res.nextStates ? res.nextStates.map((s) => s.features) : [],
          done: res.done
        });
        if (++globalStep % TRAIN_EVERY === 0 && replay.count >= BATCH_SIZE) await trainStep();
        if (globalStep % TARGET_UPDATE_EVERY === 0) updateTarget();
      }
      states = res.nextStates;
      done = res.done;
      info = res.info;
    }
    return info;
  }

  for (let ep = 0; ep < episodes; ep++) {
    const info = await runEpisode(true, true);

    if (ep % EVAL_EVERY === 0) {
      // Оценка чистой политикой, без шума и без записи в буфер: по этой цифре видно,
      // учится ли сеть на самом деле, а не «сколько шума в ε-жадном прогоне».
      const evalInfo = await runEpisode(false, false);
      if (evalInfo.lines > bestEvalLines) {
        bestEvalLines = evalInfo.lines;
        await saveModelToDisk(model, './model-best');
      }
      console.log(
        `ep=${ep} eps=${(Math.max(0.02, 1.0 - ep / (episodes * 0.98))).toFixed(2)} ` +
        `train lines=${info.lines} eval lines=${evalInfo.lines} loss=${lastLoss.toFixed(4)} step=${globalStep}`
      );
    } else if (ep % 20 === 0) {
      console.log(`ep=${ep} eps=${(Math.max(0.02, 1.0 - ep / (episodes * 0.98))).toFixed(2)} lines=${info.lines} pieces=${info.pieces}`);
    }
  }

  await saveModelToDisk(model, './model');
  console.log(`Обучение завершено. Финальная модель: ./model, лучшая по eval: ./model-best (${bestEvalLines} линий)`);
}

train().catch(console.error);