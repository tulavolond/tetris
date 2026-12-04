// env.js
export const SHAPES = {
  I: [[1,1,1,1]],
  O: [[1,1],[1,1]],
  T: [[0,1,0],[1,1,1]],
  S: [[0,1,1],[1,1,0]],
  Z: [[1,1,0],[0,1,1]],
  J: [[1,0,0],[1,1,1]],
  L: [[0,0,1],[1,1,1]],
};
export const SHAPE_NAMES = Object.keys(SHAPES);
export const COLORS = { I:1, O:2, T:3, S:4, Z:5, J:6, L:7 };

export class TetrisEnv {
  constructor({ width = 10, height = 20, maxPieces = 500 } = {}) {
    this.W = width;
    this.H = height;
    this.maxPieces = maxPieces;
    this.reset();
  }

  _randomPiece() {
    const name = SHAPE_NAMES[(Math.random() * SHAPE_NAMES.length) | 0];
    return { name, shape: SHAPES[name].map(r => r.slice()) };
  }

  _rotate(shape) {
    const h = shape.length, w = shape[0].length;
    const out = Array.from({ length: w }, () => Array(h).fill(0));
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        out[x][h - 1 - y] = shape[y][x];
    return out;
  }

  _collide(board, shape, x, y) {
    const h = shape.length, w = shape[0].length;
    for (let dy = 0; dy < h; dy++) {
      for (let dx = 0; dx < w; dx++) {
        if (!shape[dy][dx]) continue;
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || nx >= this.W || ny >= this.H) return true;
        if (ny >= 0 && board[ny][nx]) return true;
      }
    }
    return false;
  }

  _simulateDrop(board, shape, x, color) {
    const copy = board.map(r => r.slice());
    let y = -shape.length;
    if (this._collide(copy, shape, x, y + 1)) return null; // Game over
    while (!this._collide(copy, shape, x, y + 1)) y++;

    const h = shape.length, w = shape[0].length;
    for (let dy = 0; dy < h; dy++)
      for (let dx = 0; dx < w; dx++)
        if (shape[dy][dx] && y + dy >= 0)
          copy[y + dy][x + dx] = color;

    const kept = copy.filter(row => row.some(v => v === 0));
    const cleared = this.H - kept.length;
    const pad = Array.from({ length: cleared }, () => Array(this.W).fill(0));
    return { board: pad.concat(kept), cleared };
  }

  _getFeatures(board, cleared) {
    const heights = [];
    for (let x = 0; x < this.W; x++) {
      let y = 0;
      while (y < this.H && !board[y][x]) y++;
      heights.push(this.H - y);
    }
    const aggHeight = heights.reduce((a, b) => a + b, 0);

    let holes = 0;
    for (let x = 0; x < this.W; x++) {
      let seen = false;
      for (let y = 0; y < this.H; y++) {
        if (board[y][x]) seen = true;
        else if (seen) holes++;
      }
    }

    let bumpiness = 0;
    for (let x = 0; x < this.W - 1; x++) {
      bumpiness += Math.abs(heights[x] - heights[x + 1]);
    }

    // Нормализованный вектор из 4 признаков
    return [cleared / 4, aggHeight / 200, holes / 50, bumpiness / 50];
  }

  // Возвращает все возможные конечные постановки текущей фигуры
  getNextStates() {
    const states = [];
    let shape = this.cur.shape;
    const seen = new Set();

    for (let rot = 0; rot < 4; rot++) {
      const key = JSON.stringify(shape);
      if (!seen.has(key)) {
        seen.add(key);
        const w = shape[0].length;
        for (let x = 0; x <= this.W - w; x++) {
          const sim = this._simulateDrop(this.board, shape, x, COLORS[this.cur.name]);
          if (sim) {
            states.push({
              x,
              rot,
              board: sim.board,
              cleared: sim.cleared,
              features: this._getFeatures(sim.board, sim.cleared)
            });
          }
        }
      }
      shape = this._rotate(shape);
    }
    return states;
  }

  reset() {
    this.board = Array.from({ length: this.H }, () => Array(this.W).fill(0));
    this.cur = this._randomPiece();
    this.linesCleared = 0;
    this.piecesPlaced = 0;
    this.done = false;
    return this.getNextStates();
  }

  step(chosenState) {
    if (!chosenState) {
      this.done = true;
      return { reward: -5, done: true, info: this.info() };
    }

    this.board = chosenState.board;
    this.piecesPlaced++;
    this.linesCleared += chosenState.cleared;

    // Награда за выживание + квадратичный бонус за линии (1->1, 2->4, 3->9, 4->16)
    const reward = 0.1 + (chosenState.cleared ** 2) * 2;

    this.cur = this._randomPiece();
    const nextStates = this.getNextStates();
    if (nextStates.length === 0 || this.piecesPlaced >= this.maxPieces) {
      this.done = true;
    }

    return { nextStates, reward: this.done && nextStates.length === 0 ? -5 : reward, done: this.done, info: this.info() };
  }

  info() {
    return { lines: this.linesCleared, pieces: this.piecesPlaced };
  }

  render() {
    console.clear();
    console.log(`Линий: ${this.linesCleared} | Фигур: ${this.piecesPlaced} | Следующая: ${this.cur.name}`);
    console.log('+' + '--'.repeat(this.W) + '+');
    for (const row of this.board) {
      console.log('|' + row.map(v => (v ? '[]' : ' .')).join('') + '|');
    }
    console.log('+' + '--'.repeat(this.W) + '+');
  }
}





























// // env.js
// export const SHAPES = {
//   I: [[1,1,1,1]],
//   O: [[1,1],[1,1]],
//   T: [[0,1,0],[1,1,1]],
//   S: [[0,1,1],[1,1,0]],
//   Z: [[1,1,0],[0,1,1]],
//   J: [[1,0,0],[1,1,1]],
//   L: [[0,0,1],[1,1,1]],
// };
// export const SHAPE_NAMES = Object.keys(SHAPES);
// export const COLORS = { I:1, O:2, T:3, S:4, Z:5, J:6, L:7 };

// export class TetrisEnv {
//   constructor({ width = 10, height = 20, maxSteps = 1000 } = {}) {
//     this.W = width;
//     this.H = height;
//     this.maxSteps = maxSteps;
//     this.actionSpace = 5; // 0=left 1=right 2=rotate 3=softdrop 4=harddrop
//     this.reset();
//   }

//   _randomPiece() {
//     const name = SHAPE_NAMES[(Math.random() * SHAPE_NAMES.length) | 0];
//     return { name, shape: SHAPES[name].map(r => r.slice()) };
//   }

//   _rotate(shape) {
//     const h = shape.length, w = shape[0].length;
//     const out = Array.from({ length: w }, () => Array(h).fill(0));
//     for (let y = 0; y < h; y++)
//       for (let x = 0; x < w; x++)
//         out[x][h - 1 - y] = shape[y][x];
//     return out;
//   }

//   _collide(shape, x, y) {
//     const h = shape.length, w = shape[0].length;
//     for (let dy = 0; dy < h; dy++) {
//       for (let dx = 0; dx < w; dx++) {
//         if (!shape[dy][dx]) continue;
//         const nx = x + dx, ny = y + dy;
//         if (nx < 0 || nx >= this.W || ny >= this.H) return true;
//         if (ny >= 0 && this.board[ny][nx]) return true;
//       }
//     }
//     return false;
//   }

//   _lockPiece(shape, x, y, color) {
//     const h = shape.length, w = shape[0].length;
//     for (let dy = 0; dy < h; dy++)
//       for (let dx = 0; dx < w; dx++)
//         if (shape[dy][dx] && y + dy >= 0)
//           this.board[y + dy][x + dx] = color;
//     this._clearLines();
//   }

//   _clearLines() {
//     const kept = this.board.filter(row => row.some(v => v === 0));
//     const cleared = this.H - kept.length;
//     if (cleared) {
//       this.linesCleared += cleared;
//       this.reward += this._lineReward(cleared);
//       const pad = Array.from({ length: cleared }, () => Array(this.W).fill(0));
//       this.board = pad.concat(kept);
//     }
//   }

//   _lineReward(n) {
//     return { 1: 10, 2: 30, 3: 50, 4: 100 }[n] || 0;
//   }

//   _spawn() {
//     this.cur = this.next;
//     this.next = this._randomPiece();
//     this.curX = (this.W >> 1) - ((this.cur.shape[0].length) >> 1);
//     this.curY = -this.cur.shape.length;
//     this.curColor = COLORS[this.cur.name];
//     if (this._collide(this.cur.shape, this.curX, this.curY + 1)) {
//       this.done = true;
//     }
//   }

//   reset() {
//     this.board = Array.from({ length: this.H }, () => Array(this.W).fill(0));
//     this.next = this._randomPiece();
//     this.cur = null;
//     this.linesCleared = 0;
//     this.piecesPlaced = 0;
//     this.steps = 0;
//     this.reward = 0;
//     this.done = false;
//     this._spawn();
//     return this.getObservation();
//   }

//   getObservation() {
//     const size = this.H * this.W;
//     const obs = new Float32Array(size * 3);
//     for (let y = 0; y < this.H; y++)
//       for (let x = 0; x < this.W; x++)
//         obs[y * this.W + x] = this.board[y][x] / 7;
//     this._drawLayer(this.cur.shape, this.curX, this.curY, this.curColor, obs, size);
//     const nw = this.next.shape[0].length;
//     this._drawLayer(this.next.shape, this.W - nw, 0, COLORS[this.next.name], obs, size * 2);
//     return obs;
//   }

//   _drawLayer(shape, x, y, color, obs, offset) {
//     const h = shape.length, w = shape[0].length;
//     for (let dy = 0; dy < h; dy++)
//       for (let dx = 0; dx < w; dx++)
//         if (shape[dy][dx]) {
//           const ny = y + dy, nx = x + dx;
//           if (ny >= 0 && ny < this.H && nx >= 0 && nx < this.W)
//             obs[offset + ny * this.W + nx] = color / 7;
//         }
//   }

//   step(action) {
//     if (this.done) return { obs: this.getObservation(), reward: 0, done: true, info: this.info() };
//     let reward = 0;
//     this.steps++;

//     if (action === 0) {
//       if (!this._collide(this.cur.shape, this.curX - 1, this.curY)) this.curX--;
//     } else if (action === 1) {
//       if (!this._collide(this.cur.shape, this.curX + 1, this.curY)) this.curX++;
//     } else if (action === 2) {
//       const r = this._rotate(this.cur.shape);
//       if (!this._collide(r, this.curX, this.curY)) this.cur.shape = r;
//     }

//     if (action === 4) {
//       while (!this._collide(this.cur.shape, this.curX, this.curY + 1)) {
//         this.curY++;
//       }
//       this._lockAndSpawn();
//       reward += 0.1;
//     } else {
//       if (!this._collide(this.cur.shape, this.curX, this.curY + 1)) {
//         this.curY++;
//       } else {
//         this._lockAndSpawn();
//         reward += 0.1;
//       }
//     }

//     reward += this.reward;
//     this.reward = 0;

//     const heights = this._columnHeights();
//     const maxHeight = Math.max(...heights);
//     reward -= 0.005 * (heights.reduce((a, b) => a + b, 0) / this.H);
//     reward -= 0.02 * this._countHoles();
//     if (maxHeight > this.H - 4) reward -= 0.05;

//     let done = this.done;
//     if (done) reward -= 10;
//     if (this.steps >= this.maxSteps) done = true;

//     return { obs: this.getObservation(), reward, done, info: this.info() };
//   }

//   _lockAndSpawn() {
//     this._lockPiece(this.cur.shape, this.curX, this.curY, this.curColor);
//     this.piecesPlaced++;
//     this._spawn();
//   }

//   _columnHeights() {
//     const hs = [];
//     for (let x = 0; x < this.W; x++) {
//       let y = 0;
//       while (y < this.H && !this.board[y][x]) y++;
//       hs.push(this.H - y);
//     }
//     return hs;
//   }

//   _countHoles() {
//     let holes = 0;
//     for (let x = 0; x < this.W; x++) {
//       let seen = false;
//       for (let y = 0; y < this.H; y++) {
//         if (this.board[y][x]) seen = true;
//         else if (seen) holes++;
//       }
//     }
//     return holes;
//   }

//   info() {
//     return { lines: this.linesCleared, pieces: this.piecesPlaced };
//   }

//   render() {
//     const grid = this.board.map(row => row.map(v => (v ? '[]' : ' .')));
//     const h = this.cur.shape.length, w = this.cur.shape[0].length;
//     for (let dy = 0; dy < h; dy++) {
//       for (let dx = 0; dx < w; dx++) {
//         if (this.cur.shape[dy][dx]) {
//           const ny = this.curY + dy, nx = this.curX + dx;
//           if (ny >= 0 && ny < this.H && nx >= 0 && nx < this.W) grid[ny][nx] = '##';
//         }
//       }
//     }
//     console.clear();
//     console.log(`Линий: ${this.linesCleared} | Фигур: ${this.piecesPlaced} | Шаг: ${this.steps}`);
//     console.log('+' + '--'.repeat(this.W) + '+');
//     for (const row of grid) console.log('|' + row.join('') + '|');
//     console.log('+' + '--'.repeat(this.W) + '+');
//   }
// }















// // env.js
// export const SHAPES = {
//   I: [[1,1,1,1]],
//   O: [[1,1],[1,1]],
//   T: [[0,1,0],[1,1,1]],
//   S: [[0,1,1],[1,1,0]],
//   Z: [[1,1,0],[0,1,1]],
//   J: [[1,0,0],[1,1,1]],
//   L: [[0,0,1],[1,1,1]],
// };
// export const SHAPE_NAMES = Object.keys(SHAPES);
// export const COLORS = { I:1, O:2, T:3, S:4, Z:5, J:6, L:7 };

// export class TetrisEnv {
//   constructor({ width = 10, height = 20, maxSteps = 1000 } = {}) {
//     this.W = width;
//     this.H = height;
//     this.maxSteps = maxSteps;
//     this.actionSpace = 5; // 0=left 1=right 2=rotate 3=softdrop 4=harddrop
//     this.reset();
//   }

//   _randomPiece() {
//     const name = SHAPE_NAMES[(Math.random() * SHAPE_NAMES.length) | 0];
//     return { name, shape: SHAPES[name].map(r => r.slice()) };
//   }

//   _rotate(shape) {
//     // поворот по часовой
//     const h = shape.length, w = shape[0].length;
//     const out = Array.from({ length: w }, () => Array(h).fill(0));
//     for (let y = 0; y < h; y++)
//       for (let x = 0; x < w; x++)
//         out[x][h - 1 - y] = shape[y][x];
//     return out;
//   }

//   _collide(shape, x, y) {
//     const h = shape.length, w = shape[0].length;
//     for (let dy = 0; dy < h; dy++) {
//       for (let dx = 0; dx < w; dx++) {
//         if (!shape[dy][dx]) continue;
//         const nx = x + dx, ny = y + dy;
//         if (nx < 0 || nx >= this.W || ny >= this.H) return true;
//         if (ny >= 0 && this.board[ny][nx]) return true;
//       }
//     }
//     return false;
//   }

//   _lockPiece(shape, x, y, color) {
//     const h = shape.length, w = shape[0].length;
//     for (let dy = 0; dy < h; dy++)
//       for (let dx = 0; dx < w; dx++)
//         if (shape[dy][dx] && y + dy >= 0)
//           this.board[y + dy][x + dx] = color;
//     this._clearLines();
//   }

// _clearLines() {
//   // Оставляем строки, где есть хотя бы одна ПУСТАЯ клетка (т.е. не заполненные полностью)
//   const kept = this.board.filter(row => row.some(v => v === 0));
//   const cleared = this.H - kept.length;
//   if (cleared) {
//     this.linesCleared += cleared;
//     this.reward += this._lineReward(cleared);
//     const pad = Array.from({ length: cleared }, () => Array(this.W).fill(0));
//     this.board = pad.concat(kept);
//   }
// }

//   _lineReward(n) {
//     return { 1: 1, 2: 3, 3: 5, 4: 8 }[n] || 0;
//   }

//   _spawn() {
//     this.cur = this.next;
//     this.next = this._randomPiece();
//     this.curX = (this.W >> 1) - ((this.cur.shape[0].length) >> 1);
//     this.curY = -this.cur.shape.length;
//     this.curColor = COLORS[this.cur.name];
//     if (this._collide(this.cur.shape, this.curX, this.curY + 1)) {
//       this.done = true;
//     }
//   }

//   reset() {
//     this.board = Array.from({ length: this.H }, () => Array(this.W).fill(0));
//     this.next = this._randomPiece();
//     this.cur = null;
//     this.linesCleared = 0;
//     this.piecesPlaced = 0;
//     this.steps = 0;
//     this.reward = 0;
//     this.done = false;
//     this._spawn();
//     return this.getObservation();
//   }

//   /** Возвращает плоский Float32Array: 3 канала × H × W. */
//   getObservation() {
//     const size = this.H * this.W;
//     const obs = new Float32Array(size * 3);
//     // канал 0: board
//     for (let y = 0; y < this.H; y++)
//       for (let x = 0; x < this.W; x++)
//         obs[y * this.W + x] = this.board[y][x] / 7;
//     // канал 1: текущая фигура
//     this._drawLayer(this.cur.shape, this.curX, this.curY, this.curColor, obs, size);
//     // канал 2: следующая фигура в правом верхнем углу
//     const nw = this.next.shape[0].length;
//     this._drawLayer(this.next.shape, this.W - nw, 0, COLORS[this.next.name], obs, size * 2);
//     return obs;
//   }

//   _drawLayer(shape, x, y, color, obs, offset) {
//     const h = shape.length, w = shape[0].length;
//     for (let dy = 0; dy < h; dy++)
//       for (let dx = 0; dx < w; dx++)
//         if (shape[dy][dx]) {
//           const ny = y + dy, nx = x + dx;
//           if (ny >= 0 && ny < this.H && nx >= 0 && nx < this.W)
//             obs[offset + ny * this.W + nx] = color / 7;
//         }
//   }

//   step(action) {
//     if (this.done) return { obs: this.getObservation(), reward: 0, done: true, info: this.info() };
//     let reward = 0;
//     this.steps++;

//     if (action === 0) {
//       if (!this._collide(this.cur.shape, this.curX - 1, this.curY)) this.curX--;
//     } else if (action === 1) {
//       if (!this._collide(this.cur.shape, this.curX + 1, this.curY)) this.curX++;
//     } else if (action === 2) {
//       const r = this._rotate(this.cur.shape);
//       if (!this._collide(r, this.curX, this.curY)) this.cur.shape = r;
//     } else if (action === 3) {
//       if (!this._collide(this.cur.shape, this.curX, this.curY + 1)) {
//         this.curY++; reward += 0.1;
//       } else {
//         this._lockAndSpawn();
//       }
//     } else if (action === 4) {
//       while (!this._collide(this.cur.shape, this.curX, this.curY + 1)) {
//         this.curY++; reward += 0.1;
//       }
//       this._lockAndSpawn();
//     }

//     reward += this.reward;
//     this.reward = 0;

//     // штрафы за высоту и дырки
//     const heights = this._columnHeights();
//     reward -= 0.01 * heights.reduce((a, b) => a + b, 0) / this.H;
//     reward -= 0.05 * this._countHoles();

//     let done = this.done;
//     if (done) reward -= 10;
//     if (this.steps >= this.maxSteps) done = true;

//     return { obs: this.getObservation(), reward, done, info: this.info() };
//   }

//   _lockAndSpawn() {
//     this._lockPiece(this.cur.shape, this.curX, this.curY, this.curColor);
//     this.piecesPlaced++;
//     this._spawn();
//   }

//   _columnHeights() {
//     const hs = [];
//     for (let x = 0; x < this.W; x++) {
//       let y = 0;
//       while (y < this.H && !this.board[y][x]) y++;
//       hs.push(this.H - y);
//     }
//     return hs;
//   }

//   _countHoles() {
//     let holes = 0;
//     for (let x = 0; x < this.W; x++) {
//       let seen = false;
//       for (let y = 0; y < this.H; y++) {
//         if (this.board[y][x]) seen = true;
//         else if (seen) holes++;
//       }
//     }
//     return holes;
//   }

//   info() {
//     return { lines: this.linesCleared, pieces: this.piecesPlaced };
//   }
// }