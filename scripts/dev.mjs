import { spawn, spawnSync } from 'node:child_process';
import net from 'node:net';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const backendDir = path.join(rootDir, 'backend');
const frontendDir = path.join(rootDir, 'frontend');
const isWin = process.platform === 'win32';

const strictPorts =
  process.env.STRICT_PORTS === '1' || process.argv.includes('--strict');

function parsePort(raw, fallback, label) {
  if (!raw) return fallback;
  const parsed = Number.parseInt(raw, 10);
  if (!Number.isInteger(parsed) || parsed < 1 || parsed > 65535) {
    throw new Error(`Invalid ${label} port: "${raw}". Expected an integer between 1 and 65535.`);
  }
  return parsed;
}

function canListen(port, host) {
  return new Promise((resolve) => {
    const server = net.createServer();
    server.unref();
    server.once('error', (err) => {
      if (err.code === 'EAFNOSUPPORT' || err.code === 'EADDRNOTAVAIL') {
        resolve(true);
      } else {
        resolve(false);
      }
    });
    server.listen({ port, host, exclusive: true }, () => {
      server.close(() => resolve(true));
    });
  });
}

async function isPortAvailable(port, hosts) {
  for (const host of hosts) {
    const available = await canListen(port, host);
    if (!available) return false;
  }
  return true;
}

async function resolvePort(preferred, label, hosts, reserved = new Set()) {
  if (!reserved.has(preferred) && (await isPortAvailable(preferred, hosts))) {
    return preferred;
  }
  if (strictPorts) {
    throw new Error(
      `${label} port ${preferred} is already in use. Stop the process using it or re-run without --strict / STRICT_PORTS=1.`
    );
  }
  for (let candidate = preferred + 1; candidate < preferred + 25 && candidate <= 65535; candidate++) {
    if (!reserved.has(candidate) && (await isPortAvailable(candidate, hosts))) {
      console.warn(
        `\x1b[33m[dev]\x1b[0m ${label} port ${preferred} is already in use; using ${candidate} instead.`
      );
      return candidate;
    }
  }
  throw new Error(`Could not find a free port for ${label} starting at ${preferred}.`);
}

function prefixStream(stream, label, colorCode) {
  let buffer = '';
  stream.on('data', (chunk) => {
    buffer += chunk.toString();
    // Split on \r as well so tqdm progress bars flush live instead of buffering until completion.
    const lines = buffer.split(/\r\n|\n|\r/);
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
  if (!child || !child.pid || child.exitCode !== null) return;
  if (isWin) {
    spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], {
      stdio: 'ignore',
    });
  } else {
    try {
      process.kill(-child.pid, 'SIGTERM');
    } catch {
      try {
        child.kill('SIGTERM');
      } catch {
        // Already exited
      }
    }
  }
}

async function main() {
  const requestedApiPort = parsePort(process.env.API_PORT, 8000, 'API');
  const requestedWebPort = parsePort(process.env.WEB_PORT, 5173, 'Web');

  const reserved = new Set();
  const apiPort = await resolvePort(requestedApiPort, 'Backend API', ['127.0.0.1'], reserved);
  reserved.add(apiPort);
  const webPort = await resolvePort(requestedWebPort, 'Frontend web', ['::1', '127.0.0.1'], reserved);
  reserved.add(webPort);

  const defaultCorsOrigins = [
    `http://localhost:${webPort}`,
    `http://127.0.0.1:${webPort}`,
    'http://localhost:5173',
    'http://127.0.0.1:5173',
    'http://localhost:3000',
    'http://127.0.0.1:3000',
  ];
  const corsOrigins =
    process.env.CORS_ORIGINS || Array.from(new Set(defaultCorsOrigins)).join(',');

  console.log('Starting Song-to-Notes...');
  console.log(`  Backend:  http://127.0.0.1:${apiPort} (docs: /docs)`);
  console.log(`  Frontend: http://localhost:${webPort}`);
  console.log('  Press Ctrl+C to stop both.\n');

  const backend = spawn(
    'python',
    ['-m', 'uvicorn', 'app.main:app', '--reload', '--host', '127.0.0.1', '--port', String(apiPort)],
    {
      cwd: backendDir,
      env: {
        ...process.env,
        TASK_BACKEND: process.env.TASK_BACKEND || 'local',
        CORS_ORIGINS: corsOrigins,
      },
      stdio: ['ignore', 'pipe', 'pipe'],
      detached: !isWin,
    }
  );

  const frontend = spawn(
    isWin ? 'npm.cmd' : 'npm',
    ['run', 'dev', '--', '--port', String(webPort), '--strictPort'],
    {
      cwd: frontendDir,
      env: {
        ...process.env,
        API_PORT: String(apiPort),
      },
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
  function cleanup() {
    killTree(frontend);
    killTree(backend);
  }

  function shutdown(code = 0) {
    if (shuttingDown) return;
    shuttingDown = true;
    console.log('\nStopping Song-to-Notes...');
    cleanup();
    process.exit(code);
  }

  process.on('SIGINT', () => shutdown(0));
  process.on('SIGTERM', () => shutdown(0));
  process.on('SIGHUP', () => shutdown(0));
  process.on('exit', cleanup);

  backend.on('error', (err) => {
    console.error(`[api] Failed to start: ${err.message}`);
    shutdown(1);
  });

  frontend.on('error', (err) => {
    console.error(`[web] Failed to start: ${err.message}`);
    shutdown(1);
  });

  backend.on('exit', (code) => {
    if (!shuttingDown) {
      console.error(`[api] Exited with code ${code ?? 'unknown'}`);
      shutdown(code || 1);
    }
  });

  frontend.on('exit', (code) => {
    if (!shuttingDown) {
      console.error(`[web] Exited with code ${code ?? 'unknown'}`);
      shutdown(code || 1);
    }
  });
}

main().catch((err) => {
  console.error(`\x1b[31m[dev]\x1b[0m ${err.message}`);
  process.exit(1);
});
