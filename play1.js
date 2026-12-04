// play.js
import * as tf from '@tensorflow/tfjs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { TetrisEnv } from './env.js';

async function loadModelFromDisk(dirPath) {
  const modelJSON = JSON.parse(await fs.readFile(path.join(dirPath, 'model.json'), 'utf8'));
  const weightsBuffer = await fs.readFile(path.join(dirPath, 'weights.bin'));
  const weightData = weightsBuffer.buffer.slice(
    weightsBuffer.byteOffset,
    weightsBuffer.byteOffset + weightsBuffer.byteLength
  );

  return tf.loadLayersModel(tf.io.fromMemory({
    modelTopology: modelJSON.modelTopology,
    weightSpecs: modelJSON.weightsManifest[0].weights,
    weightData
  }));
}

async function play() {
  const model = await loadModelFromDisk('./model');
  const env = new TetrisEnv({ maxPieces: 1000 });
  let nextStates = env.reset();
  let done = false;

  while (!done && nextStates.length > 0) {
    const scores = tf.tidy(() => {
      const feats = tf.tensor2d(nextStates.map(s => s.features));
      return model.predict(feats).dataSync();
    });

    let bestIdx = 0;
    for (let i = 1; i < scores.length; i++) {
      if (scores[i] > scores[bestIdx]) bestIdx = i;
    }

    const res = env.step(nextStates[bestIdx]);
    nextStates = res.nextStates;
    done = res.done;

    env.render();
    await new Promise(r => setTimeout(r, 280));
  }

  console.log('Игра окончена!');
}

play().catch(console.error);


































// // play.js
// import * as tf from '@tensorflow/tfjs';
// import fs from 'node:fs/promises';
// import path from 'node:path';
// import { TetrisEnv } from './env.js';

// const OBS_SIZE = 3 * 20 * 10;
// const ACTION_NAMES = ['Влево', 'Вправо', 'Поворот', 'Вниз', 'Сброс'];

// async function loadModelFromDisk(dirPath) {
//   const modelJSON = JSON.parse(await fs.readFile(path.join(dirPath, 'model.json'), 'utf8'));
//   const weightsBuffer = await fs.readFile(path.join(dirPath, 'weights.bin'));
//   const weightData = weightsBuffer.buffer.slice(
//     weightsBuffer.byteOffset,
//     weightsBuffer.byteOffset + weightsBuffer.byteLength
//   );

//   return tf.loadLayersModel(tf.io.fromMemory({
//     modelTopology: modelJSON.modelTopology,
//     weightSpecs: modelJSON.weightsManifest[0].weights,
//     weightData
//   }));
// }

// async function play() {
//   const model = await loadModelFromDisk('./model');
//   const env = new TetrisEnv({ maxSteps: 1000 });
//   let obs = env.reset();
//   let done = false;

//   while (!done) {
//     const action = tf.tidy(() => {
//       const t = tf.tensor2d(obs, [1, OBS_SIZE]);
//       return model.predict(t).argMax(1).dataSync()[0];
//     });

//     const res = env.step(action);
//     obs = res.obs;
//     done = res.done;

//     env.render();
//     console.log(`Последнее действие: ${ACTION_NAMES[action]}`);
//     await new Promise(r => setTimeout(r, 80));
//   }

//   console.log('Игра окончена!');
// }

// play().catch(console.error);




















// // play.js
// import * as tf from '@tensorflow/tfjs';
// import fs from 'node:fs/promises';
// import path from 'node:path';
// import { TetrisEnv } from './env.js';

// const OBS_SIZE = 3 * 20 * 10;
// const ACTION_NAMES = ['Влево', 'Вправо', 'Поворот', 'Вниз', 'Сброс'];

// // Загрузка модели с диска для чистого @tensorflow/tfjs
// async function loadModelFromDisk(dirPath) {
//   const modelJSON = JSON.parse(await fs.readFile(path.join(dirPath, 'model.json'), 'utf8'));
//   const weightsBuffer = await fs.readFile(path.join(dirPath, 'weights.bin'));
//   const weightData = weightsBuffer.buffer.slice(
//     weightsBuffer.byteOffset,
//     weightsBuffer.byteOffset + weightsBuffer.byteLength
//   );

//   return tf.loadLayersModel(tf.io.fromMemory({
//     modelTopology: modelJSON.modelTopology,
//     weightSpecs: modelJSON.weightsManifest[0].weights,
//     weightData
//   }));
// }

// async function play() {
//   const model = await loadModelFromDisk('./model');
//   const env = new TetrisEnv({ maxSteps: 1000 });
//   let obs = env.reset();
//   let done = false;
//   let step = 0;

//   while (!done) {
//     // Выбираем действие с максимальной вероятностью (greedy / argmax)
//     const action = tf.tidy(() => {
//       const t = tf.tensor2d(obs, [1, OBS_SIZE]);
//       return model.predict(t).argMax(1).dataSync()[0];
//     });

//     const res = env.step(action);
//     obs = res.obs;
//     done = res.done;
//     step++;

//     // Если в вашем TetrisEnv есть метод render(), можно раскомментировать строку ниже:
//     // if (typeof env.render === 'function') env.render();

//     console.log(`Шаг ${step}: действие=${ACTION_NAMES[action] ?? action} | линий=${res.info.lines} | фигур=${res.info.pieces}`);
//   }

//   console.log('Игра окончена!');
// }

// play().catch(console.error);
