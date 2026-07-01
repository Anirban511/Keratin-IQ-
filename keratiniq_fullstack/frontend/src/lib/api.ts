/**
 * lib/api.ts
 * Typed API client for the KeratinIQ backend.
 *
 * The backend base URL comes from NEXT_PUBLIC_API_URL (set in Vercel env).
 * The JWT is stored in localStorage and attached to every request.
 */

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

// ── token storage ─────────────────────────────────────────────
const TOKEN_KEY = "keratiniq_token";

export const tokenStore = {
  get: () => (typeof window !== "undefined" ? localStorage.getItem(TOKEN_KEY) : null),
  set: (t: string) => localStorage.setItem(TOKEN_KEY, t),
  clear: () => localStorage.removeItem(TOKEN_KEY),
};

// ── types (mirror the backend Pydantic schemas) ──────────────────
export interface User {
  id: string;
  email: string;
  full_name: string | null;
  created_at: string;
}

export interface RecommendationItem {
  category: string;
  name: string;
  brand: string;
  price: number;
  fit_score: number;
  reasons: string[];
}

export interface Recommendation {
  items: RecommendationItem[];
  total_price: number;
  currency: string;
  needs_dermatologist: boolean;
  referral_note: string | null;
}

export interface KeratinBreakdown {
  score: number;
  thickness: number;
  cuticle: number;
  breakage: number;
  source: string;
}

export interface ScanResult {
  id: string;
  predicted_class: string;
  predicted_display: string;
  confidence: number;
  risk: string;
  keratin_score: number | null;
  keratin: KeratinBreakdown | null;
  probabilities: Record<string, number>;
  needs_dermatologist: boolean;
  recommendation: Recommendation;
  created_at: string;
}

export interface ScanSummary {
  id: string;
  predicted_class: string;
  predicted_display: string;
  confidence: number;
  risk: string;
  created_at: string;
}

export interface Analytics {
  total_scans: number;
  distribution: Record<string, number>;
  mean_confidence: number;
  low_confidence_share: number;
  per_class: { condition: string; count: number; avg_confidence: number }[];
}

// ── core request helper ──────────────────────────────────────────
async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const token = tokenStore.get();
  const headers: Record<string, string> = { ...(options.headers as Record<string, string>) };
  if (token) headers["Authorization"] = `Bearer ${token}`;

  const res = await fetch(`${API_URL}/api${path}`, { ...options, headers });

  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {}
    throw new Error(detail);
  }
  return res.json();
}

// ── auth ───────────────────────────────────────────────────────
export const api = {
  register: (email: string, password: string, full_name?: string) =>
    request<{ access_token: string; user: User }>("/auth/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, password, full_name }),
    }),

  login: (email: string, password: string) =>
    request<{ access_token: string; user: User }>("/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, password }),
    }),

  me: () => request<User>("/auth/me"),

  // ── scans ──────────────────────────────────────────────────────
  analyze: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<ScanResult>("/scans/analyze", { method: "POST", body: form });
  },

  history: () => request<ScanSummary[]>("/scans"),

  getScan: (id: string) => request<ScanResult>(`/scans/${id}`),

  // ── analytics ───────────────────────────────────────────────────
  analytics: () => request<Analytics>("/analytics"),
};
