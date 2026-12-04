// render.js
import { COLORS } from './env.js';

const PALETTE = ['#000', '#00f0f0', '#f0f000', '#a000f0', '#00f000', '#f00000', '#0000f0', '#f0a000'];

export function render(canvas, env) {
  const ctx = canvas.getContext('2d');
  const cell = canvas.width / env.W;
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // сетка
  ctx.strokeStyle = '#1a1a1a';
  for (let x = 0; x <= env.W; x++) {
    ctx.beginPath(); ctx.moveTo(x*cell, 0); ctx.lineTo(x*cell, canvas.height); ctx.stroke();
  }
  for (let y = 0; y <= env.H; y++) {
    ctx.beginPath(); ctx.moveTo(0, y*cell); ctx.lineTo(canvas.width, y*cell); ctx.stroke();
  }

  // поле
  for (let y = 0; y < env.H; y++)
    for (let x = 0; x < env.W; x++)
      if (env.board[y][x]) drawCell(ctx, x, y, cell, PALETTE[env.board[y][x]]);

  // текущая фигура
  if (env.cur) {
    const s = env.cur.shape;
    for (let dy = 0; dy < s.length; dy++)
      for (let dx = 0; dx < s[0].length; dx++)
        if (s[dy][dx]) {
          const ny = env.curY + dy, nx = env.curX + dx;
          if (ny >= 0) drawCell(ctx, nx, ny, cell, PALETTE[env.curColor]);
        }
  }
}

function drawCell(ctx, x, y, cell, color) {
  ctx.fillStyle = color;
  ctx.fillRect(x*cell + 1, y*cell + 1, cell - 2, cell - 2);
}