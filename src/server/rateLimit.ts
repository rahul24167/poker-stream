import type { NextFunction, Request, Response } from "express";

export interface RateLimitRuleOptions {
  /** Time window in milliseconds. */
  windowMs: number;
  /** Maximum allowed hits per key within a window. */
  max: number;
  /** Namespace prefix so separate endpoint tiers maintain isolated counters. */
  name: string;
  /** Optional custom key extractor (defaults to `req.ip`). */
  keyFn?: (req: Request) => string;
  /** Optional custom clock for deterministic tests. */
  nowFn?: () => number;
  /** Maximum distinct keys retained before expired entries are evicted. */
  maxTrackedKeys?: number;
  /** Disable enforcement (e.g. when RATE_LIMIT_ENABLED=false). */
  disabled?: boolean;
}

interface CounterBucket {
  count: number;
  resetAt: number;
}

export interface RateLimitCheckResult {
  allowed: boolean;
  limit: number;
  remaining: number;
  resetAt: number;
  retryAfterSec: number;
}

/**
 * Fixed-window in-memory rate limiter with bounded bucket eviction,
 * `RateLimit-*` / `Retry-After` headers, and configurable key extraction.
 */
export class InMemoryRateLimiter {
  private readonly windowMs: number;
  private readonly max: number;
  private readonly name: string;
  private readonly keyFn: (req: Request) => string;
  private readonly nowFn: () => number;
  private readonly maxTrackedKeys: number;
  private readonly disabled: boolean;
  private readonly buckets = new Map<string, CounterBucket>();

  constructor(options: RateLimitRuleOptions) {
    this.windowMs = Math.max(1_000, options.windowMs);
    this.max = Math.max(1, options.max);
    this.name = options.name;
    this.keyFn = options.keyFn ?? ((req) => req.ip || req.socket.remoteAddress || "unknown");
    this.nowFn = options.nowFn ?? (() => Date.now());
    this.maxTrackedKeys = Math.max(100, options.maxTrackedKeys ?? 10_000);
    this.disabled = Boolean(options.disabled);
  }

  public checkKey(rawKey: string): RateLimitCheckResult {
    const now = this.nowFn();
    if (this.disabled) {
      return {
        allowed: true,
        limit: this.max,
        remaining: this.max,
        resetAt: now + this.windowMs,
        retryAfterSec: 0,
      };
    }

    const key = `${this.name}:${rawKey}`;
    if (this.buckets.size >= this.maxTrackedKeys && !this.buckets.has(key)) {
      this.evictExpired(now);
    }

    let bucket = this.buckets.get(key);
    if (!bucket || now >= bucket.resetAt) {
      bucket = { count: 0, resetAt: now + this.windowMs };
      this.buckets.set(key, bucket);
    }

    bucket.count += 1;
    const remaining = Math.max(0, this.max - bucket.count);
    const allowed = bucket.count <= this.max;
    const retryAfterSec = allowed ? 0 : Math.max(1, Math.ceil((bucket.resetAt - now) / 1000));

    return {
      allowed,
      limit: this.max,
      remaining,
      resetAt: bucket.resetAt,
      retryAfterSec,
    };
  }

  public middleware() {
    return (req: Request, res: Response, next: NextFunction): void => {
      const result = this.checkKey(this.keyFn(req));
      const resetEpochSec = Math.ceil(result.resetAt / 1000);

      res.setHeader("X-RateLimit-Limit", String(result.limit));
      res.setHeader("X-RateLimit-Remaining", String(result.remaining));
      res.setHeader("X-RateLimit-Reset", String(resetEpochSec));

      if (!result.allowed) {
        res.setHeader("Retry-After", String(result.retryAfterSec));
        res.status(429).json({
          error: `Too many requests (${this.name}). Retry in ${result.retryAfterSec}s.`,
          retryAfterSec: result.retryAfterSec,
        });
        return;
      }

      next();
    };
  }

  public clear(): void {
    this.buckets.clear();
  }

  private evictExpired(now: number): void {
    for (const [key, bucket] of this.buckets.entries()) {
      if (now >= bucket.resetAt) {
        this.buckets.delete(key);
      }
    }
    // If still above cap after removing expired entries, trim oldest entries
    if (this.buckets.size >= this.maxTrackedKeys) {
      const excess = this.buckets.size - Math.floor(this.maxTrackedKeys * 0.8);
      let dropped = 0;
      for (const key of this.buckets.keys()) {
        this.buckets.delete(key);
        dropped++;
        if (dropped >= excess) break;
      }
    }
  }
}

export function parsePositiveIntEnv(raw: string | undefined, fallback: number): number {
  if (!raw) return fallback;
  const n = Number(raw.trim());
  return Number.isFinite(n) && n >= 1 ? Math.floor(n) : fallback;
}
