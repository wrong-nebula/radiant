import { defineConfig } from 'vitest/config';

// Verification suite (Node, no GPU): exact-FP32 CPU reference of the network vs path-traced references.
export default defineConfig({
  test: {
    environment: 'node',
    include: ['tests/**/*.test.ts'],
    testTimeout: 600_000,
    hookTimeout: 600_000,
    pool: 'forks',
    reporters: ['default'],
  },
});
