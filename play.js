// play.js
import * as tf from '@tensorflow/tfjs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { TetrisEnv } from './env.js';

const NUM_FEATURES = 4;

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

function drawFrame(env, shape, curX, curY) {
  const grid = env.board.map(row => row.map(v => (v ? '[]' : ' .')));
  const h = shape.length, w = shape[0].length;
  for (let dy = 0; dy < h; dy++) {
    for (let dx = 0; dx < w; dx++) {
      if (shape[dy][dx]) {
        const ny = curY + dy, nx = curX + dx;
        if (ny >= 0 && ny < env.H && nx >= 0 && nx < env.W) {
          grid[ny][nx] = '##'; // Падающая фигура
        }
      }
    }
  }
  console.clear();
  console.log(`Линий: ${env.linesCleared} | Фигур: ${env.piecesPlaced} | Фигура: ${env.cur.name}`);
  console.log('+' + '--'.repeat(env.W) + '+');
  for (const row of grid) console.log('|' + row.join('') + '|');
  console.log('+' + '--'.repeat(env.W) + '+');
}

async function animateDrop(env, chosenState, delayMs = 45) {
  let shape = env.cur.shape.map(r => r.slice());
  let x = (env.W >> 1) - (shape[0].length >> 1);
  let y = 0;

  // 1. Анимация поворотов
  for (let r = 0; r < chosenState.rot; r++) {
    shape = env._rotate(shape);
    drawFrame(env, shape, x, y);
    await new Promise(res => setTimeout(res, delayMs));
  }

  // 2. Анимация сдвига влево или вправо до целевого столбца
  while (x !== chosenState.x) {
    x += x < chosenState.x ? 1 : -1;
    drawFrame(env, shape, x, y);
    await new Promise(res => setTimeout(res, delayMs));
  }

  // 3. Анимация падения до столкновения
  while (!env._collide(env.board, shape, x, y + 1)) {
    y++;
    drawFrame(env, shape, x, y);
    await new Promise(res => setTimeout(res, delayMs));
  }
}

async function play() {
  const model = await loadModelFromDisk('./model');
  const env = new TetrisEnv({ maxPieces: 1000 });
  let nextStates = env.reset();
  let done = false;

  while (!done && nextStates.length > 0) {
    const scores = tf.tidy(() => {
      const feats = tf.tensor2d(nextStates.map(s => s.features), [nextStates.length, NUM_FEATURES]);
      return model.predict(feats).dataSync();
    });

    let bestIdx = 0;
    for (let i = 1; i < scores.length; i++) {
      if (scores[i] > scores[bestIdx]) bestIdx = i;
    }

    const chosen = nextStates[bestIdx];

    // Плавно показываем поворот, сдвиг и падение фигуры
    await animateDrop(env, chosen, 40);

    const res = env.step(chosen);
    nextStates = res.nextStates;
    done = res.done;
  }

  env.render();
  console.log('\n==============================');
  console.log('ИГРА ОКОНЧЕНА!');
  console.log(`Собрано линий: ${env.linesCleared}`);
  console.log(`Установлено фигур: ${env.piecesPlaced}`);
  console.log('==============================');

}

play().catch(console.error);























// // play.js
// import * as tf from '@tensorflow/tfjs';
// import fs from 'node:fs/promises';
// import path from 'node:path';
// import { TetrisEnv } from './env.js';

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
//   const env = new TetrisEnv({ maxPieces: 1000 });
//   let nextStates = env.reset();
//   let done = false;

//   while (!done && nextStates.length > 0) {
//     const scores = tf.tidy(() => {
//       const feats = tf.tensor2d(nextStates.map(s => s.features));
//       return model.predict(feats).dataSync();
//     });

//     let bestIdx = 0;
//     for (let i = 1; i < scores.length; i++) {
//       if (scores[i] > scores[bestIdx]) bestIdx = i;
//     }

//     const res = env.step(nextStates[bestIdx]);
//     nextStates = res.nextStates;
//     done = res.done;

//     env.render();
//     await new Promise(r => setTimeout(r, 280));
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
