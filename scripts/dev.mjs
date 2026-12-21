import { spawn } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const backendDir = path.join(rootDir, 'backend');
const frontendDir = path.join(rootDir, 'frontend');
const isWin = process.platform === 'win32';

const apiPort = process.env.API_PORT || '8000';
const webPort = process.env.WEB_PORT || '5173';

function prefixStream(stream, label, colorCode) {
  let buffer = '';
  stream.on('data', (chunk) => {
    buffer += chunk.toString();
    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop() ?? '';
    for (const line of lines) {
      if (line.length > 0) {
        process.stdout.write(`\x1b[${colorCode}m[${label}]\x1b[0m ${line}\n`);
      }
    }
  });
  stream.on('end', () => {
    if (buffer.length > 0) {
      process.stdout.write(`\x1b[${colorCode}m[${label}]\x1b[0m ${buffer}\n`);
    }
  });
}

function killTree(child) {
  if (!child || child.exitCode !== null) return;
  if (isWin) {
    spawn('taskkill', ['/PID', String(child.pid), '/T', '/F'], {
      stdio: 'ignore',
    });
  } else {
    try {
      process.kill(-child.pid, 'SIGTERM');
    } catch {
      child.kill('SIGTERM');
    }
  }
}

console.log('Starting Song-to-Notes...');
console.log(`  Backend:  http://127.0.0.1:${apiPort} (docs: /docs)`);
console.log(`  Frontend: http://localhost:${webPort}`);
console.log('  Press Ctrl+C to stop both.\n');

const backend = spawn(
  'python',
  ['-m', 'uvicorn', 'app.main:app', '--reload', '--host', '127.0.0.1', '--port', apiPort],
  {
    cwd: backendDir,
    env: { ...process.env, TASK_BACKEND: process.env.TASK_BACKEND || 'local' },
    stdio: ['ignore', 'pipe', 'pipe'],
    detached: !isWin,
  }
);

const frontend = spawn(
  isWin ? 'npm.cmd' : 'npm',
  ['run', 'dev', '--', '--port', webPort, '--strictPort'],
  {
    cwd: frontendDir,
    stdio: ['ignore', 'pipe', 'pipe'],
    detached: !isWin,
    shell: isWin,
  }
);

prefixStream(backend.stdout, 'api', '33');
prefixStream(backend.stderr, 'api', '33');
prefixStream(frontend.stdout, 'web', '36');
prefixStream(frontend.stderr, 'web', '36');

let shuttingDown = false;
function shutdown(code = 0) {
  if (shuttingDown) return;
  shuttingDown = true;
  console.log('\nStopping Song-to-Notes...');
  killTree(frontend);
  killTree(backend);
  setTimeout(() => process.exit(code), 300);
}

process.on('SIGINT', () => shutdown(0));
process.on('SIGTERM', () => shutdown(0));

backend.on('error', (err) => {
  console.error(`[api] Failed to start: ${err.message}`);
  shutdown(1);
});

frontend.on('error', (err) => {
  console.error(`[web] Failed to start: ${err.message}`);
  shutdown(1);
});

backend.on('exit', (code) => {
  if (!shuttingDown && code !== 0 && code !== null) {
    console.error(`[api] Exited with code ${code}`);
    shutdown(code);
  }
});

frontend.on('exit', (code) => {
  if (!shuttingDown && code !== 0 && code !== null) {
    console.error(`[web] Exited with code ${code}`);
    shutdown(code);
  }
});
