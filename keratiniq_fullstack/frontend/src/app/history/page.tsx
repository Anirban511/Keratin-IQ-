"use client";

import { useState, useEffect } from "react";
import { useRouter } from "next/navigation";
import Navbar from "@/components/Navbar";
import { useAuth } from "@/lib/auth";
import { api, ScanSummary } from "@/lib/api";

export default function HistoryPage() {
  const { user, loading } = useAuth();
  const router = useRouter();
  const [scans, setScans] = useState<ScanSummary[]>([]);
  const [busy, setBusy] = useState(true);

  useEffect(() => {
    if (!loading && !user) { router.push("/login"); return; }
    if (user) {
      api.history().then(setScans).finally(() => setBusy(false));
    }
  }, [loading, user, router]);

  if (loading || !user) return null;

  return (
    <>
      <Navbar />
      <main className="max-w-3xl mx-auto px-4 py-10">
        <h1 className="text-2xl font-bold text-brand mb-6">Scan History</h1>
        {busy ? (
          <p className="text-gray-500">Loading…</p>
        ) : scans.length === 0 ? (
          <p className="text-gray-500">No scans yet. Analyze an image to get started.</p>
        ) : (
          <div className="space-y-2">
            {scans.map((s) => (
              <div key={s.id} className="bg-white rounded-lg border border-gray-200 p-4 flex justify-between items-center">
                <div>
                  <p className="font-medium text-sm">{s.predicted_display}</p>
                  <p className="text-xs text-gray-400">
                    {new Date(s.created_at).toLocaleString()}
                  </p>
                </div>
                <div className="text-right">
                  <p className="text-sm text-brand-light">{(s.confidence * 100).toFixed(0)}% conf</p>
                  <p className="text-xs text-gray-400 uppercase">{s.risk} risk</p>
                </div>
              </div>
            ))}
          </div>
        )}
      </main>
    </>
  );
}
